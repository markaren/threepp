"""Vulkan deferred renderer + G-buffer AOV readback.

Skips entirely on a GL-only build (threepp.HAS_VULKAN is False). On a Vulkan
build these require a Vulkan-capable GPU.
"""
import gc
import importlib.util
import math
import os
import time

import numpy as np
import pytest

import threepp as tp

pytestmark = pytest.mark.skipif(not tp.HAS_VULKAN, reason="built without the Vulkan backend")

# Same 4:3 aspect as the old 128x96, but wide enough that no window manager
# clamps it: a headless canvas on Windows falls back to a hidden window, and
# the WM enforces a minimum window width (~232 px), so a 128-wide canvas gets
# a 232-wide swapchain and every (H, W) shape assertion fails.
W, H = 320, 240


@pytest.fixture(scope="module")
def vk_canvas():
    return tp.Canvas("vk-test", width=W, height=H, headless=True, vsync=False)


@pytest.fixture(scope="module")
def vk_renderer(vk_canvas):
    r = tp.VulkanRenderer(vk_canvas)
    r.render_scale = 1.0  # the AOVs have the shape of the picture
    return r


def skip_without_ray_tracing(renderer):
    """For a test of something that traces rays (lidar, depth sensor, BLAS):
    skipped on a device without ray tracing, or under
    THREEPP_VULKAN_NO_RT=1, so the file also runs in that mode."""
    if not renderer.ray_tracing:
        pytest.skip("needs ray tracing (ray query + acceleration structures)")


def make_scene():
    scene = tp.Scene()
    scene.background = 0x202830
    mat = tp.MeshStandardMaterial()
    mat.color = 0xff5533
    scene.add(tp.Mesh(tp.BoxGeometry(), mat))
    scene.add(tp.HemisphereLight(0xffffff, 0x404040, 1.0))
    sun = tp.DirectionalLight(0xffffff, 3.0)
    sun.position.set(3, 5, 2)
    scene.add(sun)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    cam.position.set(1.5, 1.5, 3.0)
    cam.look_at(0, 0, 0)
    return scene, cam


def test_rgb_render(vk_renderer):
    scene, cam = make_scene()
    img = vk_renderer.render_aov(scene, cam, "rgb")
    assert img.shape == (H, W, 3) and str(img.dtype) == "uint8"
    # The background's channels differ, so a spread across the image holds on an
    # empty frame. The orange box has to fill the middle, over the background.
    box = img[H // 2 - 10:H // 2 + 10, W // 2 - 10:W // 2 + 10].mean(axis=(0, 1))
    background = img[:20, :20].mean(axis=(0, 1))
    assert box[0] > background[0] + 60 and box[0] > box[2] + 40, "no shaded box in the frame"


def test_fast_mode_is_asked_for_and_follows_with_a_frame(vk_renderer):
    """fast_mode is the request, fast_mode_active what the last frame was drawn
    with (its pictures: tests/renderers/VulkanPicture_test.cpp)."""
    assert vk_renderer.fast_mode is False and vk_renderer.fast_mode_active is False
    vk_renderer.fast_mode = True
    try:
        assert vk_renderer.fast_mode is True and vk_renderer.fast_mode_active is False
        with pytest.raises(AttributeError):
            vk_renderer.fast_mode_active = True
    finally:
        vk_renderer.fast_mode = False
    assert vk_renderer.fast_mode is False


def test_no_ray_tracing_fallback_renders():
    """THREEPP_VULKAN_NO_RT=1 runs the renderer as on a device without ray
    query: no acceleration structures, every ray misses. It still draws a lit
    frame: the box is there and brighter than the background."""
    prev = os.environ.get("THREEPP_VULKAN_NO_RT")
    os.environ["THREEPP_VULKAN_NO_RT"] = "1"
    try:
        canvas = tp.Canvas("vk-test-nort", width=W, height=H, headless=True, vsync=False)
        renderer = tp.VulkanRenderer(canvas)
        assert renderer.ray_tracing is False
        scene, cam = make_scene()
        for _ in range(3):
            renderer.render(scene, cam)
        img = renderer.read_pixels()[..., :3]
        assert img.shape == (H, W, 3)
        assert len(np.unique(img.reshape(-1, 3), axis=0)) > 1
        luma = img.astype(np.float64).mean(axis=2)
        box = luma[H // 2 - 10:H // 2 + 10, W // 2 - 10:W // 2 + 10].mean()
        background = luma[:12, :12].mean()                 # top-left corner: sky colour
        assert box > background + 10, f"box {box:.1f} vs background {background:.1f}"

        # The sun casts the box's shadow from a shadow map: on a ground plane
        # the patch the box hides from the sun is darker than the ground
        # beside it.
        assert renderer.shadow_mode_active == "sm"
        ground_mat = tp.MeshStandardMaterial()
        ground_mat.color = 0x808080                       # mid grey: the lit side stays below 255
        ground = tp.Mesh(tp.PlaneGeometry(20, 20), ground_mat)
        ground.rotation.x = -math.pi / 2
        ground.position.y = -0.5
        scene.add(ground)
        for c in scene.children:
            if isinstance(c, tp.DirectionalLight):
                c.position.set(-4, 5, 0)                  # the shadow falls toward +x
        for _ in range(8):
            renderer.render(scene, cam)
        img = renderer.read_pixels()[..., :3]
        luma = img.astype(np.float64).mean(axis=2)
        vp = cam.projection_matrix.to_numpy() @ cam.matrix_world_inverse.to_numpy()

        def ground_patch(x, z):
            p = vp @ np.array([x, -0.5, z, 1.0])
            u = int((p[0] / p[3] * 0.5 + 0.5) * W)
            v = int((0.5 - p[1] / p[3] * 0.5) * H)
            return luma[v - 3:v + 4, u - 3:u + 4].mean()

        shadowed = ground_patch(1.1, 0.0)                 # just past the box, away from the sun
        lit = ground_patch(-0.2, 1.4)                     # in front of the box, open to the sun
        # Measured 128 vs 165 (the hemisphere light fills the shadow).
        assert shadowed + 20.0 < lit, f"shadowed ground {shadowed:.1f} vs lit ground {lit:.1f}"
    finally:
        if prev is None:
            os.environ.pop("THREEPP_VULKAN_NO_RT", None)
        else:
            os.environ["THREEPP_VULKAN_NO_RT"] = prev


def test_pass_timings_rows_partition_the_graph(vk_renderer):
    """pass_timings is the render graph's own table: one (name, view, gpu_ms)
    row per pass in execution order, opened by graph.entry and closed by
    graph.exit, every row under view 0 on a single-view render, and the rows'
    sum no more than the frame's span (they partition the graph, which sits
    inside the command buffer gpu_total_ms measures)."""
    scene, cam = make_scene()
    for _ in range(4):                                    # read a frame later, like frame_timings
        vk_renderer.render(scene, cam)
    rows = vk_renderer.pass_timings
    ft = dict(vk_renderer.frame_timings)
    if not rows:
        pytest.skip("no timestamp support on this device")
    names = [name for name, _, _ in rows]
    assert names[0] == "graph.entry" and names[-1] == "graph.exit"
    assert "gbuffer" in names and "post" in names
    assert all(view == 0 for _, view, _ in rows)
    assert all(isinstance(ms, float) and ms >= 0.0 for _, _, ms in rows)
    assert sum(ms for _, _, ms in rows) <= ft["gpu_total_ms"] + 0.25


def _renderer_without_presents(title):
    """A canvas and renderer of their own, with presents suppressed. The switch
    is read once, at context creation, so it is set for the constructor only."""
    prev = os.environ.get("THREEPP_VULKAN_SUPPRESS_PRESENT")
    os.environ["THREEPP_VULKAN_SUPPRESS_PRESENT"] = "1"
    try:
        canvas = tp.Canvas(title, width=W, height=H, headless=True, vsync=False)
        r = tp.VulkanRenderer(canvas)
        r.render_scale = 1.0
        return r
    finally:
        if prev is None:
            del os.environ["THREEPP_VULKAN_SUPPRESS_PRESENT"]
        else:
            os.environ["THREEPP_VULKAN_SUPPRESS_PRESENT"] = prev


def _flat_scene(background):
    scene = tp.Scene()
    scene.background = background
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    return scene, cam


def _hud_patch():
    """A blue unlit square over the middle of the view, and its 2D camera."""
    hud = tp.Scene()
    patch = tp.MeshBasicMaterial()
    patch.color = 0x0000ff
    hud.add(tp.Mesh(tp.PlaneGeometry(1, 1), patch))
    cam = tp.OrthographicCamera(-W / H, W / H, 1, -1, 0.1, 10)
    cam.position.z = 1
    return hud, cam


def _centre(img):
    return _dominant(img[img.shape[0] // 2, img.shape[1] // 2][:3])


def _change_background(renderer, scene, colour):
    """Change the background and restart the temporal history. The TAA takes a
    frame to tell a change from its own jitter, so without the reset the first
    frame after a full-screen change is still the old picture: (248, 7, 0) for
    red to green. With the reset that frame is the new picture, and a readback of
    an older swapchain image still reads the old one."""
    scene.background = colour
    renderer.reset_temporal_history()


@pytest.mark.parametrize("presents", ["presenting", "suppressed"])
def test_save_frame_writes_the_frame_it_rendered(vk_renderer, presents, tmp_path):
    """save_frame renders a frame and reads it back in one call. render() only
    records: the submit and the present run from the canvas frame-end callback,
    after the animate body returns. The readback used to copy the swapchain
    image before that, so the PNG held whatever the image carried from its
    previous use: the scene as it was three frames earlier (two with presents
    suppressed, which pins one image per in-flight slot), or an image nothing
    had ever drawn into when save_frame was the first call. A still taken after
    a loop of render() calls looked right only because nothing had changed in
    between."""
    renderer = vk_renderer
    scene, cam = _flat_scene(0xff0000)

    def saved(name):
        path = tmp_path / name
        renderer.save_frame(scene, cam, str(path))
        return tp.TextureLoader(False).load(str(path), False).to_numpy()[..., :3]

    if presents == "suppressed":
        # A renderer of its own, so this is also the first-call case.
        renderer = _renderer_without_presents("vk-test-save-frame")
        first = saved("first.png")
        assert _centre(first) == "r", f"first call: {first[H // 2, W // 2]}"

    for _ in range(3):
        renderer.render(scene, cam)
    _change_background(renderer, scene, 0x00ff00)
    png = saved("changed.png")
    assert _centre(png) == "g", f"after the change: {png[H // 2, W // 2]}"
    # The file and read_pixels() are the same frame, so the same bytes.
    assert np.array_equal(png, renderer.read_pixels())


def test_readback_inside_the_frame_returns_that_frame(vk_canvas, vk_renderer):
    """The same readback from inside the animate body, which is how the C++
    examples take their stills (render(), then writeFramebuffer()). The readback
    finishes the frame to read it, so what it returns is what was recorded up to
    that point: the scene, and a HUD pass rendered before it."""
    scene, cam = _flat_scene(0xff0000)
    hud, hud_cam = _hud_patch()
    got = {}

    for _ in range(3):
        vk_renderer.render(scene, cam)
    _change_background(vk_renderer, scene, 0x00ff00)

    def scene_then_readback():
        vk_renderer.render(scene, cam)
        got["scene"] = vk_renderer.read_pixels()

    assert vk_canvas.animate_once(scene_then_readback)
    assert _centre(got["scene"]) == "g", f"scene: {got['scene'][H // 2, W // 2]}"
    assert np.array_equal(got["scene"], vk_renderer.read_pixels())

    def hud_then_readback():
        vk_renderer.render(scene, cam)
        vk_renderer.render(hud, hud_cam)
        got["hud"] = vk_renderer.read_pixels()

    assert vk_canvas.animate_once(hud_then_readback)
    assert _centre(got["hud"]) == "b", f"HUD patch: {got['hud'][H // 2, W // 2]}"
    assert _dominant(got["hud"][5, 5]) == "g", f"scene beside the HUD: {got['hud'][5, 5]}"


def test_motion_points_from_a_pixel_to_where_its_surface_was(vk_renderer):
    """Rows count downwards, and so does the motion's y: a box that went right
    and up came from the left and below."""
    scene, cam = make_scene()
    box = scene.children[0]
    cam.position.set(0, 0, 4)
    cam.look_at(0, 0, 0)
    r = vk_renderer

    def centre():
        rows, cols = np.nonzero(r.read_instance_ids(scene, cam))
        return np.array([cols.mean(), rows.mean()])

    before = centre()
    box.position.set(0.1, 0.2, 0)
    after = centre()
    box.position.set(0, 0, 0)
    r.render(scene, cam)
    r.render(scene, cam)
    box.position.set(0.1, 0.2, 0)
    flow = r.read_motion(scene, cam)
    x, y = after.round().astype(int)
    assert (after - before)[0] > 3 and (after - before)[1] < -6, (before, after)
    # The box's front is nearer than its middle, so it moves a little further.
    assert np.allclose(flow[y, x], before - after, rtol=0.25), (flow[y, x], before - after)
    typed = r.read_aovs_typed(scene, cam, ["motion"])["motion"]
    assert typed.shape == flow.shape


def test_one_call_draws_one_frame(vk_renderer):
    """render() and the reads that render draw one frame each, outside the canvas
    loop too: the box's step between two calls is the motion of the second, and a
    path trace gains one frame's samples a call."""
    scene, cam = make_scene()
    box = scene.children[0]
    r = vk_renderer
    for _ in range(3):
        r.render(scene, cam)
    assert np.abs(r.last_motion()).max() < 0.01        # nothing moves

    def stepped(call):
        box.position.x += 0.1
        call()
        return float(np.abs(r.last_motion()).max())

    calls = {
        "render": lambda: r.render(scene, cam),
        "read_depth": lambda: r.read_depth(scene, cam),
        "read_normals_float": lambda: r.read_normals_float(scene, cam),
        "read_instance_ids": lambda: r.read_instance_ids(scene, cam),
        "read_class_ids": lambda: r.read_class_ids(scene, cam),
        "read_motion": lambda: r.read_motion(scene, cam),
        "read_aovs_typed": lambda: r.read_aovs_typed(scene, cam, ["rgb", "motion"]),
        "render_aov": lambda: r.render_aov(scene, cam, "rgb"),
    }
    for name, call in calls.items():
        assert stepped(call) > 3.0, f"{name}() drew the moved box more than once"
    r.render(scene, cam)
    assert np.abs(r.last_motion()).max() < 0.01        # drawn again where it stood

    if r.ray_tracing:
        r.path_trace_begin(samples_per_frame=2)
        try:
            for i in range(1, 4):
                r.render(scene, cam)
                assert r.path_trace_samples == 2 * i
        finally:
            r.path_trace_stop()


@pytest.mark.parametrize("camera", ["perspective", "orthographic"])
def test_the_first_frame_after_a_resize_can_be_read(vk_canvas, vk_renderer, camera, tmp_path):
    """canvas.set_size() and one call: the frame it draws has the new size, and
    so has what is read of it. The resize was made when that frame had ended,
    and the picture went with it."""
    r = vk_renderer
    scene, cam = make_scene()
    if camera == "orthographic":
        cam = tp.OrthographicCamera(-2, 2, 1.5, -1.5, 0.1, 100)
        cam.position.set(1.5, 1.5, 3.0)
        cam.look_at(0, 0, 0)

    def after_render(read):
        r.render(scene, cam)
        return read()

    def saved():
        path = str(tmp_path / "frame.png")
        r.save_frame(scene, cam, path)
        return tp.TextureLoader(False).load(path, False).to_numpy()[..., :3]

    reads = {
        "read_pixels": lambda: after_render(r.read_pixels),
        "save_frame": saved,
        "read_scene_pixels": lambda: after_render(r.read_scene_pixels),
        "read_depth": lambda: r.read_depth(scene, cam),
    }
    r.scene_capture = True
    try:
        for i, (name, read) in enumerate(reads.items()):
            w, h = [(400, 300), (280, 210)][i % 2]
            vk_canvas.set_size(w, h)
            img = read()
            assert img.shape[:2] == (h, w), name
            box, background = img[h // 2, w // 2], img[5, 5]
            if name == "read_depth":
                assert 2.0 < box < 4.0 and not 2.0 < background < 4.0, f"{name}: {box}, {background}"
            else:
                assert int(box[0]) > int(background[0]) + 60, f"{name}: {box}, {background}"
    finally:
        r.scene_capture = False
        vk_canvas.set_size(W, H)                           # the shared fixture's size
        r.render(scene, cam)


def test_deferred_read_pixels_gives_the_same_frames_one_call_late():
    """read_pixels(deferred=True) returns the frame the call before queued, without waiting for
    the one just rendered. The frames are the ones read_pixels() gives, bit for bit: a new
    renderer each time, a box that turns and the clock set, so every frame is its own."""
    def frames(read):
        canvas = tp.Canvas("vk-deferred", width=W, height=H, headless=True, vsync=False)
        r = tp.VulkanRenderer(canvas)
        scene, cam = make_scene()
        box = scene.children[0]
        out = []
        for i in range(8):
            box.rotation.y = 0.3 * i
            r.sim_time = i / 60
            r.render(scene, cam)
            out.append(read(r, i))
        return out, r.flush_pixels(), r.flush_pixels()

    now, nothing, _ = frames(lambda r, i: r.read_pixels())
    assert nothing is None                      # nothing was queued
    assert not np.array_equal(now[0], now[-1])  # the box did turn
    late, last, after = frames(lambda r, i: r.read_pixels(deferred=True))
    assert late[0] is None and last is not None and after is None
    for i, (a, b) in enumerate(zip(now, late[1:] + [last])):
        assert b.shape == (H, W, 3) and b.dtype == np.uint8
        assert np.array_equal(a, b), f"frame {i}: {np.abs(a.astype(int) - b).max()} levels apart"

    # a read of the frame itself in between leaves the queue alone
    def both(r, i):
        a = r.read_pixels(deferred=True)
        return a, r.read_pixels()
    pairs, last, _ = frames(both)
    for a, b, (_, direct) in zip(now, [p[0] for p in pairs[1:]] + [last], pairs):
        assert np.array_equal(a, b) and np.array_equal(a, direct)


def test_gbuffer_and_scene_reads_inside_the_frame_return_that_frame(vk_canvas, vk_renderer):
    """read_pixels() inside the animate body finishes the frame to read it
    (above); the G-buffer and scene-capture reads do the same. They handed back
    the frame before: render() only records inside the canvas loop."""
    scene, cam = make_scene()

    def read():
        return vk_renderer.read_gbuffer_aov_raw("depth").copy(), vk_renderer.read_scene_pixels()

    vk_renderer.scene_capture = True
    try:
        for _ in range(3):
            vk_renderer.render(scene, cam)
        old_depth, old_colour = read()
        cam.position.set(-3.0, 0.5, 1.0)                   # a view unlike the one before
        cam.look_at(0, 0, 0)
        vk_renderer.reset_temporal_history()
        got = {}

        def render_then_read():
            vk_renderer.render(scene, cam)
            got["depth"], got["colour"] = read()

        assert vk_canvas.animate_once(render_then_read)
        depth, colour = read()                             # the same frame, once it has ended
    finally:
        vk_renderer.scene_capture = False
    assert not np.array_equal(depth, old_depth) and not np.array_equal(colour, old_colour)
    np.testing.assert_array_equal(got["depth"], depth)
    np.testing.assert_array_equal(got["colour"], colour)


_LAYER_COLOURS = {"red": 0xff0000, "green": 0x00ff00, "blue": 0x0000ff, "yellow": 0xffff00,
                  "magenta": 0xff00ff, "cyan": 0x00ffff, "white": 0xffffff, "orange": 0xff8000,
                  "grey": 0x808080}


def _layered_hud():
    """A 2D scene whose layering is decided by render_order, not by the order
    things were added in, with the colour each probe point must show."""
    def quad(colour, x, y, order=0, transparent=False):
        mat = tp.MeshBasicMaterial()
        mat.color = _LAYER_COLOURS[colour]
        mat.tone_mapped = False
        mat.transparent = transparent
        mesh = tp.Mesh(tp.PlaneGeometry(0.4, 0.4), mat)
        mesh.position.set(x, y, 0)
        mesh.render_order = order
        return mesh

    hud = tp.Scene()
    # Three quads added bottom-up by render_order: the first one in is on top.
    hud.add(quad("red", -1.00, 0.60, order=2))
    hud.add(quad("green", -0.88, 0.50, order=1))
    hud.add(quad("blue", -0.76, 0.40, order=0))
    # A Group's render_order outranks the orders of the meshes inside.
    over, under = tp.Group(), tp.Group()
    over.render_order = 1
    over.add(quad("yellow", -0.15, 0.60, order=0))
    under.add(quad("magenta", -0.03, 0.48, order=5))
    hud.add(over)
    hud.add(under)
    # Opaque draws before transparent, whatever the orders say.
    hud.add(quad("cyan", 0.75, 0.60, order=0, transparent=True))
    hud.add(quad("white", 0.87, 0.48, order=5))
    # A sprite sits in the transparent list: a transparent mesh of a higher
    # order covers it, an opaque one never does.
    hud.add(quad("orange", -0.70, -0.45, order=1, transparent=True))
    label = tp.SpriteMaterial()
    label.map = tp.data_texture(np.full((2, 2, 4), 255, np.uint8), True)
    label.tone_mapped = False
    sprite = tp.Sprite(label)
    sprite.position.set(-0.95, -0.45, 0)
    sprite.scale.set(0.5, 0.5, 1)
    hud.add(sprite)
    hud.add(quad("grey", -0.95, -0.75, order=9))
    # Equal orders keep the order they were added in: the last one in is on top.
    hud.add(quad("red", 0.55, -0.40))
    hud.add(quad("green", 0.67, -0.50))
    hud.add(quad("blue", 0.79, -0.60))

    cam = tp.OrthographicCamera(-W / H, W / H, 1, -1, 0.1, 10)
    cam.position.z = 1
    probes = {(-0.88, 0.50): "red", (-0.74, 0.50): "green", (-0.62, 0.30): "blue",
              (-0.09, 0.54): "yellow", (0.11, 0.34): "magenta",
              (0.81, 0.54): "cyan", (0.99, 0.36): "white",
              (-0.80, -0.40): "orange", (-1.05, -0.62): "white", (-0.95, -0.85): "grey",
              (0.67, -0.50): "blue", (0.53, -0.50): "green", (0.40, -0.25): "red"}
    return hud, cam, probes


def _layer_at(img, x, y):
    """The name of the layer colour at a point of the 2D camera's view."""
    h, w = img.shape[:2]
    px = img[int((1 - y) / 2 * h), int((x / (W / H) + 1) / 2 * w)][:3].astype(int)
    name, colour = min(_LAYER_COLOURS.items(),
                       key=lambda kv: np.abs(px - [kv[1] >> 16, kv[1] >> 8 & 255, kv[1] & 255]).sum())
    off = np.abs(px - [colour >> 16, colour >> 8 & 255, colour & 255]).sum()
    return name if off < 60 else f"none of the layers {tuple(px)}"


def test_hud_pass_layers_by_render_order_like_gl(vk_canvas, vk_renderer, renderer):
    """The 2D pass (a second render() with an OrthographicCamera) layers a scene
    the way GLRenderer does: opaque before transparent, then the render_order of
    the enclosing Group, then the object's own, and the order of the scene graph
    only between equals. It used to draw every mesh in scene order and every
    sprite after them, so a panel added early with a high render_order was on
    top under GL and underneath under Vulkan, and no mesh could cover a label."""
    world, cam = _flat_scene(0x202830)

    hud, hud_cam, probes = _layered_hud()
    got = {}

    def scene_then_hud():
        vk_renderer.render(world, cam)
        vk_renderer.render(hud, hud_cam)
        got["vk"] = vk_renderer.read_pixels()

    assert vk_canvas.animate_once(scene_then_hud)

    # A scene of its own for GL: the two renderers share no GPU state.
    hud, hud_cam, _ = _layered_hud()
    renderer.render(world, cam)
    renderer.auto_clear = False
    try:
        renderer.clear(False, True, False)
        renderer.render(hud, hud_cam)
        got["gl"] = renderer.read_pixels()
    finally:
        renderer.auto_clear = True

    for (x, y), want in probes.items():
        seen = {name: _layer_at(img, x, y) for name, img in got.items()}
        assert seen == {"vk": want, "gl": want}, f"at ({x}, {y})"


_OCEAN_PROBES = [(0.0, 0.0), (13.5, -7.25), (-41.0, 30.5)]


def _ocean_heights(renderer, *, t0, frames=4, dt=1.0 / 30.0, pace_s=0.0, hide_after=None):
    """Render a fresh Ocean for `frames` frames with renderer.sim_time stepped
    from t0 by dt, sleeping pace_s of WALL time between frames, and return the
    CPU-mirrored wave height at a few probes. The sea is hidden from frame
    `hide_after` on."""
    scene = tp.Scene()
    scene.background = 0x202830
    ocean = tp.Ocean(size=200.0, resolution=64, wind_speed=10.0, fft_size=128)
    scene.add(ocean)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 1000)
    cam.position.set(0, 15, 40)
    cam.look_at(0, 0, 0)
    ocean.sample_height(0.0, 0.0)  # arms the GPU->CPU height readback (sticky opt-in)
    for i in range(frames):
        renderer.sim_time = t0 + i * dt
        if i == hide_after:
            ocean.visible = False
        renderer.render(scene, cam)
        if pace_s:
            time.sleep(pace_s)
    return [ocean.sample_height(x, z) for x, z in _OCEAN_PROBES]


@pytest.mark.skipif(not hasattr(tp, "Ocean"), reason="Ocean needs the Vulkan build")
def test_sim_time_pins_ocean_against_frame_pacing(vk_renderer):
    """With sim_time pinned, the same frame sequence rendered back-to-back and
    rendered with 0.1 s of wall time between frames lands the ocean on the same
    wave heights. Unpinned, the sea advances at wall speed while the app steps
    its own physics at 1/fps -- the warp_sailboat film bug, where a 1080p render
    (~90 ms/frame) got a ~5x faster ocean than the buoyancy follower expected."""
    try:
        fast = _ocean_heights(vk_renderer, t0=3.0)
        slow = _ocean_heights(vk_renderer, t0=3.0, pace_s=0.1)
        assert any(abs(h) > 1e-3 for h in fast), "height mirror never filled"
        assert slow == pytest.approx(fast, abs=1e-4)
        # The pin is what drives the field: a different pinned time is a different sea.
        later = _ocean_heights(vk_renderer, t0=4.5)
        assert later != pytest.approx(fast, abs=1e-3)
    finally:
        vk_renderer.sim_time = None


def test_a_negative_sim_time_is_refused(vk_renderer):
    """It would release the clock, and the sea would leave the simulation that floats in it."""
    try:
        vk_renderer.sim_time = 2.0
        with pytest.raises(ValueError, match="negative"):
            vk_renderer.sim_time = -0.5
        assert vk_renderer.sim_time == 2.0
    finally:
        vk_renderer.sim_time = None


@pytest.mark.skipif(not hasattr(tp, "Ocean"), reason="Ocean needs the Vulkan build")
def test_a_hidden_sea_goes_on_under_what_floats_in_it(vk_renderer):
    """A hidden sea rests, but not one whose heights are asked for: a hull keeps floating on it."""
    try:
        seen = _ocean_heights(vk_renderer, t0=3.0, frames=20)
        hidden = _ocean_heights(vk_renderer, t0=3.0, frames=20, hide_after=4)
        assert any(abs(h) > 1e-3 for h in seen), "height mirror never filled"
        assert hidden == pytest.approx(seen, abs=1e-4)
    finally:
        vk_renderer.sim_time = None


@pytest.mark.skipif(not hasattr(tp, "Ocean"), reason="Ocean needs the Vulkan build")
def test_a_sea_is_not_shaded_by_the_one_before_it(vk_renderer):
    """The shade has one set of sea inputs: they go with the sea that is drawn, though the
    program still holds the one before it. A plain sea looks the same on its own and after
    one that a zero wave climate had flattened."""
    def picture(climate):
        scene = tp.Scene()
        scene.background = 0x8090a0
        sun = tp.DirectionalLight(0xffffff, 2.0)
        sun.position.set(30, 100, 0)
        scene.add(sun)
        ocean = tp.Ocean(size=300.0, resolution=64, wind_speed=8.0, fft_size=128)
        if climate:
            ocean.set_wave_climate(np.zeros((8, 8, 4), np.float32), -150.0, -150.0, 300.0, 300.0)
        scene.add(ocean)
        cam = tp.PerspectiveCamera(50, W / H, 0.1, 1000)
        cam.position.set(0, 28, 1)
        cam.look_at(0, 0, 0)
        for i in range(60):
            vk_renderer.sim_time = 30.0 + i / 60
            vk_renderer.render(scene, cam)
        return vk_renderer.read_pixels()[..., :3].astype(np.float64).mean(axis=2), ocean

    try:
        alone, _ = picture(False)
        flat, held = picture(True)
        after, _ = picture(False)
        assert alone.std() > 3.0 * flat.std(), "the zero climate did not flatten the sea"
        assert after.std() == pytest.approx(alone.std(), rel=0.05), (alone.std(), flat.std(), after.std())
        assert after.mean() == pytest.approx(alone.mean(), rel=0.05)
    finally:
        vk_renderer.sim_time = None


@pytest.mark.skipif(not hasattr(tp, "Ocean"), reason="Ocean needs the Vulkan build")
def test_external_cascade_is_the_drawn_sea(vk_renderer):
    """A cascade supplied by the caller replaces its spectrum and inverse FFT: with one
    sine swell along x and a lower one along z on cascade 0, and the other cascades supplied
    flat, sample_height returns that field times wave_scale, with no bound harmonic added (bound_waves is on by
    default); given back, the cascade is the spectrum's sea again."""
    scene = tp.Scene()
    scene.background = 0x202830
    ocean = tp.Ocean(size=200.0, resolution=64, wind_speed=10.0, fft_size=128, wave_scale=1.5)
    scene.add(ocean)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 1000)
    cam.position.set(0, 15, 40)
    cam.look_at(0, 0, 0)
    p = ocean.params
    tile0, n0 = p.tile_size_0, p.texture_size_0
    amp, waves = 0.8, 4                                      # 4 wavelengths over the tile: 32 texels each
    k = 2.0 * np.pi * waves / tile0
    x = (np.arange(n0, dtype=np.float32) + 0.5) * (tile0 / n0)          # texel centres
    kz, amp_z = 2.0 * np.pi * 3 / tile0, 0.3                 # and a lower one along z, to tell the axes apart
    swell = (amp * np.sin(k * x)[None, :] + amp_z * np.sin(kz * x)[:, None]).astype(np.float32)   # row j along z, column i along x

    with pytest.raises(ValueError):
        ocean.set_external_cascade(0, np.zeros((n0 // 2, n0 // 2), np.float32))
    ocean.set_external_cascade(0, swell)
    for c, (tile, n) in enumerate(((p.tile_size_1, p.texture_size_1), (p.tile_size_2, p.texture_size_2)), start=1):
        if tile > 0.0:
            ocean.set_external_cascade(c, np.zeros((n, n), np.float32), np.zeros((n, n, 2), np.float32))

    probes = [(0.0, 0.0), (13.5, -7.25), (-41.0, 30.5), (3.0, 55.0)]
    ocean.sample_height(0.0, 0.0)  # arms the GPU->CPU height readback (sticky opt-in)
    try:
        for i in range(5):
            vk_renderer.sim_time = 3.0 + i / 30.0
            vk_renderer.render(scene, cam)
        got = [ocean.sample_height(px, pz) for px, pz in probes]
        want = [1.5 * float(amp * np.sin(k * px) + amp_z * np.sin(kz * pz)) for px, pz in probes]
        assert got == pytest.approx(want, abs=0.02 * 1.5 * amp), "the supplied swell is not the drawn sea"

        for c in range(3):
            ocean.clear_external_cascade(c)
        for i in range(5):
            vk_renderer.sim_time = 3.2 + i / 30.0
            vk_renderer.render(scene, cam)
        back = [ocean.sample_height(px, pz) for px, pz in probes]
        assert back != pytest.approx(want, abs=0.02), "the cascade did not go back to its spectrum"
        assert any(abs(h) > 1e-3 for h in back)
    finally:
        vk_renderer.sim_time = None


def _ocean_height_series(renderer, *, t0, frames, dt, pace_s, probe=(12.5, -7.25)):
    """Render a fresh 1400 m / 640-vertex / FFT-1024 Ocean for `frames` frames with
    renderer.sim_time stepped from t0 by dt, sleeping pace_s of WALL time after
    each frame, and return the CPU-mirrored wave height at `probe` after every
    frame (the order buoyancy code reads it in)."""
    scene = tp.Scene()
    scene.background = 0x202830
    ocean = tp.Ocean(size=1400.0, resolution=640, wind_speed=10.0, fft_size=1024, wave_scale=1.7)
    scene.add(ocean)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 5000)
    cam.position.set(0, 15, 40)
    cam.look_at(0, 0, 0)
    ocean.sample_height(0.0, 0.0)  # arms the GPU->CPU height readback (sticky opt-in)
    out = []
    for i in range(frames):
        renderer.sim_time = t0 + i * dt
        renderer.render(scene, cam)
        if pace_s:
            time.sleep(pace_s)
        out.append(ocean.sample_height(*probe))
    return out


@pytest.mark.skipif(not hasattr(tp, "Ocean"), reason="Ocean needs the Vulkan build")
def test_sample_height_mirror_is_pacing_independent():
    """DisplacedMesh.sample_height reads a CPU mirror of the GPU height field. The
    mirror must sit a FIXED number of frames behind the render, not "whatever the
    GPU had finished copying when the host looked": the same pinned sim_time
    sequence, sampled after every frame, gives the same heights flat out and with
    wall time between frames. Runs with presents suppressed (the film/bench mode),
    where the frames in flight really overlap; with a presenting hidden window the
    pipeline drains every call and the race cannot show. Before the
    per-frame-in-flight readback ring (2026-08) this differed in ~95% of frames
    at this sea (max ~3 cm; torn mixes of two frames' fields). It then still
    differed in 1-2 frames of 40 (a few mm, run to run, fast-vs-fast too) from
    two GPU-side hazards the ring could not see: the readback copy (TRANSFER)
    racing the NEXT frame's spectrum dispatch rewriting the same image, and the
    dynamic-spectrum time living in one host-mapped UBO rewritten at record
    time (frame N's cascades evolving to frame N+1's time). Both fixed 2026-08-23
    (TRANSFER->COMPUTE barrier; push-constant params)."""
    prev = os.environ.get("THREEPP_VULKAN_SUPPRESS_PRESENT")
    os.environ["THREEPP_VULKAN_SUPPRESS_PRESENT"] = "1"  # read once, at context creation
    try:
        canvas = tp.Canvas("vk-test-height-mirror", width=W, height=H, headless=True, vsync=False)
        renderer = tp.VulkanRenderer(canvas)
    finally:
        if prev is None:
            del os.environ["THREEPP_VULKAN_SUPPRESS_PRESENT"]
        else:
            os.environ["THREEPP_VULKAN_SUPPRESS_PRESENT"] = prev
    try:
        fast = _ocean_height_series(renderer, t0=3.0, frames=40, dt=1.0 / 60.0, pace_s=0.0)
        slow = _ocean_height_series(renderer, t0=3.0, frames=40, dt=1.0 / 60.0, pace_s=0.03)
        assert any(abs(h) > 1e-3 for h in fast), "height mirror never filled"
        steps = [abs(b - a) for a, b in zip(fast[4:], fast[5:])]
        assert sum(steps) / len(steps) > 1e-3, "the sea did not advance under the stepped clock"
        assert slow == pytest.approx(fast, abs=1e-6)
    finally:
        renderer.sim_time = None


def test_instance_colours_set_in_bulk_reach_the_gpu(vk_renderer):
    """InstancedMesh.set_colors marks the colours for upload itself (set_color_at
    does not): a new run of tones shows in the frames after it, with no
    instance_color_needs_update, and setting the first tones back draws what
    set_color_at plus instance_color_needs_update drew."""
    scene = tp.Scene()
    scene.background = 0x000000
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    cam.position.set(0.0, 0.0, 5.0)
    cam.look_at(0, 0, 0)
    n = 16
    inst = tp.InstancedMesh(tp.BoxGeometry(0.8, 0.8, 0.8), tp.MeshBasicMaterial(), n)
    for i in range(n):
        inst.set_matrix_at(i, tp.Matrix4().make_translation(-1.5 + (i % 4), -1.5 + (i // 4), 0.0))
    inst.instance_matrix_needs_update()
    rng = np.random.default_rng(11)
    first = rng.random((n, 3)).astype(np.float32)
    for i in range(n):
        inst.set_color_at(i, tp.Color(float(first[i, 0]), float(first[i, 1]), float(first[i, 2])))
    inst.instance_color_needs_update()
    scene.add(inst)

    def settle():
        for _ in range(24):
            vk_renderer.render(scene, cam)
        return vk_renderer.read_pixels()[..., :3].astype(np.int16)

    # The renderer's own TAA for this test: nothing moves when the tones are
    # swapped, so an upscaler has no motion to tell it its history is stale,
    # and DLSS (the default where the GPU has it) still carries up to 28/255
    # of the swapped tones 72 frames on. This test is about the upload.
    upscalers = {k: getattr(vk_renderer, k) for k in ("dlss_ray_reconstruction", "dlss", "fsr")}
    for k in upscalers:
        setattr(vk_renderer, k, False)
    try:
        a = settle()
        inst.set_colors(1.0 - first)                      # no instance_color_needs_update
        b = settle()
        inst.set_colors(first)
        c = settle()
    finally:
        for k, v in upscalers.items():
            setattr(vk_renderer, k, v)
    changed = float(np.abs(a - b).mean())
    # The tones themselves: pixels whose 3x3 neighbourhood is flat in both
    # frames (the box edges still carry the temporal history of the swap).
    def flat(img):
        p = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
        win = np.stack([p[y:y + img.shape[0], x:x + img.shape[1]] for y in range(3) for x in range(3)])
        return (win.max(axis=0) - win.min(axis=0)).max(axis=2) <= 2
    inner = flat(a) & flat(c)
    d = np.abs(a - c).max(axis=2)
    off_inner = float((d[inner] > 2).mean())
    off_all = float((d > 8).mean())
    print(f"\nbulk tones: mean change {changed:.1f}/255; set back: {100 * off_inner:.3f} % of {int(inner.sum())} "
          f"flat pixels off by > 2/255 ({100 * off_all:.2f} % of all pixels by > 8, at the edges)")
    assert changed > 10.0, "the tones set in bulk never reached the GPU"
    assert inner.sum() > 1000 and off_inner < 0.001, "set_colors drew other tones than set_color_at"


def test_aov_shapes(vk_renderer):
    scene, cam = make_scene()
    out = vk_renderer.render_aovs(scene, cam, ["rgb", "normals", "segmentation", "albedo"])
    assert set(out) == {"rgb", "normals", "segmentation", "albedo"}
    for arr in out.values():
        assert arr.shape == (H, W, 3) and str(arr.dtype) == "uint8"


def test_segmentation_has_distinct_regions(vk_renderer):
    scene, cam = make_scene()
    rgb = vk_renderer.render_aov(scene, cam, "rgb")
    normals = vk_renderer.render_aov(scene, cam, "normals")
    seg = vk_renderer.render_aov(scene, cam, "segmentation")
    assert not np.array_equal(rgb, normals)
    assert not np.array_equal(rgb, seg)
    assert not np.array_equal(normals, seg)
    # The box is one id across its faces, and the background another.
    box = seg[H // 2 - 10:H // 2 + 10, W // 2 - 10:W // 2 + 10].reshape(-1, 3)
    background = seg[:20, :20].reshape(-1, 3)
    assert (box == box[0]).all() and (background == background[0]).all()
    assert not np.array_equal(box[0], background[0])
    # ...and those two are all there is: the scene holds no third surface.
    assert int((seg == box[0]).all(axis=2).sum() + (seg == background[0]).all(axis=2).sum()) == H * W


def test_convenience_aov_accessors(vk_renderer):
    scene, cam = make_scene()
    assert vk_renderer.read_normals(scene, cam).shape == (H, W, 3)
    assert vk_renderer.read_segmentation(scene, cam).shape == (H, W, 3)
    assert vk_renderer.read_albedo(scene, cam).shape == (H, W, 3)


def test_depth_is_metric_and_planar(vk_renderer):
    # A fronto-parallel wall filling the frame. read_depth is the PLANAR
    # view-space depth, the distance along the viewing axis: the wall reads the
    # camera distance at the centre AND in the corners, where the pixel's ray is
    # 1 / cos(theta) longer. The corners say which of the two it is.
    scene = tp.Scene()
    scene.add(tp.AmbientLight(0xffffff, 1.0))
    scene.add(tp.Mesh(tp.PlaneGeometry(60, 60), tp.MeshStandardMaterial()))
    cam = tp.PerspectiveCamera(50, W / H, 0.1, 100)
    cy, cx = H // 2, W // 2
    half_h = math.tan(math.radians(25.0))               # the frame's half height at unit depth
    half_w = half_h * W / H
    corner_ray = math.sqrt(1.0 + half_w * half_w + half_h * half_h)   # ray length / planar depth at a corner
    assert corner_ray > 1.1                               # the two readings are apart enough to tell
    for dist in (3.0, 7.0, 15.0):
        cam.position.set(0, 0, dist)
        cam.look_at(0, 0, 0)
        depth = vk_renderer.read_depth(scene, cam)
        assert depth.shape == (H, W) and str(depth.dtype) == "float32"
        assert depth[cy, cx] == pytest.approx(dist, abs=0.05)
        for py_, px_ in ((2, 2), (2, W - 3), (H - 3, 2), (H - 3, W - 3)):
            assert depth[py_, px_] == pytest.approx(dist, abs=0.05), (py_, px_)
            assert depth[py_, px_] < dist * (1.0 + 0.5 * (corner_ray - 1.0))   # not the ray length


@pytest.mark.skipif(not tp.HAS_IMGUI, reason="built without imgui")
def test_imgui_over_vulkan():
    # The ImGui overlay records into the Vulkan deferred frame after the scene.
    # (Kept here, not in test_imgui.py, so a GL and a Vulkan ImGui context are
    # never alive at the same time — two live ImGui contexts crash.)
    canvas = tp.Canvas("imgui-vk", width=320, height=240, headless=True, vsync=False)
    renderer = tp.VulkanRenderer(canvas)
    ui = tp.ImguiContext(canvas, renderer)  # Vulkan backend

    scene = tp.Scene()
    scene.add(tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial()))
    scene.add(tp.AmbientLight(0xffffff, 1.0))
    cam = tp.PerspectiveCamera(60, 320 / 240, 0.1, 100)
    cam.position.set(1.5, 1.5, 3)
    cam.look_at(0, 0, 0)

    def draw():
        tp.imgui.set_next_window_pos(8, 8)
        tp.imgui.set_next_window_size(180, 120)
        tp.imgui.begin("Vulkan UI")
        tp.imgui.text("hello")
        tp.imgui.slider_float("v", 0.5, 0.0, 1.0)
        tp.imgui.end()

    for _ in range(2):  # ImGui lays a new window out in one frame and shows it in the next
        canvas.animate_once(lambda: (renderer.render(scene, cam), ui.render(draw)))
    img = renderer.read_pixels()
    panel = img[8:128, 8:188]
    assert int(panel.max()) - int(panel.min()) > 40, "Vulkan UI panel did not draw"


def _dominant(px):
    """'r', 'g' or 'b' when one channel leads the other two by a clear margin,
    'grey' when all three sit together, else None."""
    r, g, b = (int(c) for c in px)
    if max(r, g, b) - min(r, g, b) < 24:
        return "grey"
    for name, (a, o1, o2) in (("r", (r, g, b)), ("g", (g, r, b)), ("b", (b, r, g))):
        if a > o1 + 40 and a > o2 + 40:
            return name
    return None


def _ocean_scene():
    scene = tp.Scene()
    scene.add(tp.AmbientLight(0xffffff, 1.0))
    sun = tp.DirectionalLight(0xffffff, 2.0)
    sun.position.set(2, 1, 2)
    scene.add(sun)
    floor_mat = tp.MeshStandardMaterial()
    floor_mat.color = 0x050505
    floor = tp.Mesh(tp.PlaneGeometry(200, 200), floor_mat)
    floor.rotate_x(-math.pi / 2)
    floor.position.y = -5.0
    scene.add(floor)
    # Small grid + FFT so the per-frame displace/BLAS stays cheap in the test.
    ocean = tp.Ocean(size=200.0, resolution=128, fft_size=256, wind_speed=10.0)
    scene.add(ocean)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 400)
    cam.position.set(0, 8, 30)
    cam.look_at(0, 0, 0)
    return scene, cam, ocean


@pytest.mark.skipif(not hasattr(tp, "Ocean"), reason="Ocean needs the Vulkan build")
def test_sample_heights_is_sample_height_at_each_point(vk_renderer):
    """sample_heights answers many points in one call, each exactly what sample_height gives there."""
    scene = tp.Scene()
    ocean = tp.Ocean(size=200.0, resolution=64, wind_speed=10.0, fft_size=128)
    scene.add(ocean)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 1000)
    cam.position.set(0, 15, 40)
    cam.look_at(0, 0, 0)
    ocean.sample_height(0.0, 0.0)  # arms the GPU->CPU height readback (sticky opt-in)
    for i in range(4):
        vk_renderer.sim_time = i / 30.0
        vk_renderer.render(scene, cam)
    rng = np.random.default_rng(3)
    x = rng.uniform(-80.0, 80.0, 500)
    z = rng.uniform(-80.0, 80.0, 500)
    for mask in (0b111, 0b011):
        got = ocean.sample_heights(x, z, mask)
        assert got.dtype == np.float32 and got.shape == (500,)
        want = np.array([ocean.sample_height(float(a), float(b), mask) for a, b in zip(x, z)])
        assert np.array_equal(got, want)
        assert np.ptp(got) > 0.1  # a sea, not the zeros of an unread mirror
    with pytest.raises(ValueError):
        ocean.sample_heights(x, z[:10])


def test_ocean_renders_and_displaces(vk_renderer):
    scene, cam, ocean = _ocean_scene()
    # The CPU height mirror is a lazy sticky opt-in: the renderer only records
    # the GPU->host copies once something has called sample_height, and the
    # data lands the next rendered frame. Prime it BEFORE the render loop or
    # every later sample reads an (correctly) empty mirror.
    ocean.sample_height(0.0, 0.0)
    for _ in range(8):  # let the wave field evolve + the BLAS displace
        ocean.warp_toward(0.0, 0.0, 0.3)
        vk_renderer.render(scene, cam)
    img = vk_renderer.read_pixels()
    assert img.shape == (H, W, 3) and str(img.dtype) == "uint8"
    assert int(img.max()) > int(img.min()), "ocean render is flat"
    # The CPU height readback is filled by the Vulkan render -> waves vary across
    # the tile (validates the FFT/displace pipeline ran end to end).
    coords = np.linspace(-80, 80, 6)
    heights = np.array([ocean.sample_height(float(x), float(z)) for x in coords for z in coords])
    assert np.all(np.isfinite(heights))
    assert np.ptp(heights) > 1e-3, "wave height field looks flat"


def test_vessel_wash_places_her_patch_and_reports_her_races():
    """tp.VesselWash: the twin's wake model for a boat that is not a usv_rig.StripHull. The numbers of the
    model are held by the C++ VesselWash_test; this is the binding."""
    ocean = tp.Ocean(size=500.0)
    ocean.wake_field.resolution, ocean.wake_field.ripple_resolution = 1024, 512
    wash = tp.VesselWash(ocean, 1, length=28.0, half_length=14.0, half_beam=4.5, mass=355000.0)
    assert (wash.size, wash.ripple_size) == pytest.approx((120.0, 120.0))        # 20 and 10 lengths, capped
    assert tp.VesselWash(ocean, 2, length=2.0, half_length=1.0, half_beam=0.5, mass=60.0,
                         size=30.0).ripple_size == pytest.approx(20.0)
    with pytest.raises(IndexError):
        tp.VesselWash(ocean, tp.DisplacedMesh.MAX_WAKE_PATCHES, length=2.0, half_length=1.0, half_beam=0.5, mass=60.0)
    patch = ocean.wake_patch(1)
    assert patch.size == 0.0
    ocean.clear_wake_sources()
    fwd, vel = (0.0, 0.0, 1.0), (0.0, 0.0, 6.0)
    wash.update(1.0 / 60.0, (10.0, 0.0, 20.0), fwd, vel,
                [("prop", (10.0, -1.9, 8.0), (0.0, 0.0, 60000.0), 1.0, False)])
    # she sits a length inside her patch's leading edge: its centre lies 0.42 x 120 - 28 m astern
    assert (patch.center_x, patch.center_z, patch.size) == pytest.approx((10.0, 20.0 - 22.4, 120.0))
    assert (patch.ripple_center_z, patch.ripple_size) == pytest.approx((20.0 - 36.0, 120.0))
    r = wash.report["prop"]
    assert r["thrust"] == pytest.approx(60000.0)
    assert r["race"] == pytest.approx(tp.VesselWash.race(60000.0, 6.0, math.pi)) == pytest.approx(2.5595, abs=1e-3)
    assert r["run"] == pytest.approx(3.0, abs=1e-4) and 0.0 < r["aeration"] < 0.2 and r["foam"] == 0.0
    wash.put("blade", (11.0, 0.0, 19.0), (0.0, 0.0, -0.5), 0.2, aeration=0.3)
    wash.clear()
    assert patch.size == 0.0


def test_wake_ripples_are_the_waves_a_moving_weight_makes(vk_renderer):
    """A weight at rest on the water makes no waves (its still dent is taken
    out); the same weight under way leaves waves astern, which stay in the
    world when its patch moves on; a patch that is off shows none. The sea is
    flat and the sun mirrored in the middle of the frame, so every unevenness
    in the picture is a ripple's slope."""
    scene = tp.Scene()
    scene.background = 0x000000
    scene.add(tp.HemisphereLight(0xffffff, 0x404040, 0.4))
    sun = tp.DirectionalLight(0xffffff, 3.0)
    sun.position.set(0, 6, -14)
    scene.add(sun)
    ocean = tp.Ocean(size=200.0, resolution=128, fft_size=256, wind_speed=0.05, choppiness=0.0)
    ocean.params.wave_scale = 0.0
    ocean.params.foam_amount = 0.0
    wf = ocean.wake_field
    wf.resolution, wf.patches, wf.ripple_resolution = 64, 1, 128
    patch = ocean.wake_patch(0)
    patch.set(0.0, 0.0, 32.0)
    scene.add(ocean)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 400)
    cam.position.set(0, 6, 14)
    cam.look_at(0, 0, 0)
    clock = [5.0]

    def look():
        vk_renderer.reset_temporal_history()
        for _ in range(4):
            vk_renderer.sim_time = clock[0]               # four frames at one instant: the field steps once
            vk_renderer.render(scene, cam)
        return vk_renderer.read_pixels().astype(float)[H // 4:3 * H // 4, W // 8:7 * W // 8, :3].mean(axis=2)

    def differs(a, b):
        return float(np.abs(a - b).mean())

    def sail(seconds, x0, speed, dt=0.05):
        """A 4 kN weight two metres long from x0 along +x; returns where it ends."""
        x_prev = x0
        for k in range(1, int(round(seconds / dt)) + 1):
            x = x0 + speed * dt * k
            ocean.clear_wake_sources()
            ocean.add_wake_source(x, 0.0, radius=0.3, x_prev=x_prev, z_prev=0.0, push=4000.0, ax=1.0, patch=0)
            x_prev = x
            clock[0] += dt
            vk_renderer.sim_time = clock[0]
            vk_renderer.render(scene, cam)
        return x_prev

    try:
        still = look()
        sail(1.0, -9.0, 0.0)
        rest = look()
        assert differs(rest, still) < 0.2, "a weight at rest made waves"
        sail(4.0, -9.0, 2.5)
        way = look()
        assert differs(way, still) > 1.5, "a weight under way left no waves"
        ocean.clear_wake_sources()
        patch.set(3.0, 0.0, 32.0)                         # the patch moves on; the waves are the world's
        clock[0] += 0.05
        moved = look()
        assert differs(moved, still) > 1.5, "the waves went when their patch moved"
        patch.size = 0.0
        clock[0] += 0.05
        off = look()
        assert differs(off, still) < 0.2, "a patch that is off still shows waves"
    finally:
        vk_renderer.sim_time = None


def test_depthsensor_scan_is_reproducible(vk_renderer):
    skip_without_ray_tracing(vk_renderer)
    # A generated dataset is only worth recording if it can be replayed. On
    # Vulkan the range noise is drawn by the path-traced back-end the sensor
    # delegates to, so this covers the seam a GL-only test cannot: a reset that
    # stopped at the front door would leave exactly this path unreplayable.
    scene = tp.Scene()
    scene.add(tp.HemisphereLight(0xffffff, 0x404040, 1.0))
    ground = tp.Mesh(tp.BoxGeometry(20, 20, 1.0), tp.MeshStandardMaterial())
    ground.position.set(0, 0, -0.5)                       # Z-up, top at z=0
    scene.add(ground)
    cam = tp.PerspectiveCamera(55, W / H, 0.05, 100)
    cam.up.set(0, 0, 1)
    cam.position.set(3, 3, 3)
    cam.look_at(0, 0, 0)
    vk_renderer.render(scene, cam)                        # build the TLAS

    sensor = tp.DepthSensor(fov_y=70, width=64, height=64, near=0.05, far=8.0)
    sensor.position.set(0, 0, 3.0)

    # A zero model is a perfect sensor: two scans of a static scene are equal.
    sensor.noise = tp.RangeNoiseModel()
    assert np.array_equal(sensor.scan(vk_renderer, scene), sensor.scan(vk_renderer, scene))

    # With noise the stream advances (consecutive scans differ)...
    sensor.noise = tp.RangeNoiseModel(stddev=0.03, seed=99)
    first = sensor.scan(vk_renderer, scene)
    second = sensor.scan(vk_renderer, scene)
    assert not np.array_equal(first, second), "noise frozen: the stream is not advancing"
    assert first.shape == second.shape
    assert np.abs(first - second).max() > 1e-4

    # ...and re-seeding replays the episode exactly.
    sensor.reset_noise()
    assert np.array_equal(sensor.scan(vk_renderer, scene), first)

    # Scans are stamped with the sensor's sim clock, not a wall clock.
    assert sensor.last_scan_time == 0.0                   # nothing has driven it
    sensor.advance_clock(0.25)
    sensor.scan(vk_renderer, scene)
    assert sensor.last_scan_time == pytest.approx(0.25)


@pytest.mark.skipif(importlib.util.find_spec("warp") is None,
                    reason="warp-lang not installed")
def test_vertex_interop_cuda_write(vk_renderer):
    """A CUDA producer writing the renderer's own vertex buffer changes the image.

    Local-verification only: no CI job has both Vulkan and CUDA (the
    python-bindings job builds a GL preset, the lavapipe job has no GPU), so
    this never runs there.
    """
    import warp as wp

    from threepp.cuda_interop import VkInteropArray

    wp.init()
    device = wp.get_preferred_device()
    if not device.is_cuda:
        pytest.skip("no CUDA device")

    # Fixed capacity, as the contract requires: one live triangle plus a
    # degenerate tail. The Vulkan mesh path honours drawRange now, so the tail is
    # no longer the only way to hide unused triangles — this gate keeps it because
    # a degenerate tail is still valid and is what it was written against.
    # 9 tris = 27 verts = 324 position bytes — deliberately NOT 16-aligned:
    # createExternalBuffer pads the export allocation up and reports the
    # PADDED size, and the repaint-transplant below must accept export >=
    # buffer (an 8-tri / 288-byte capacity is aligned and hid exactly that).
    ntri, cap = 9, 9 * 3
    # All vertices coincident, and deliberately PARKED FAR OFF-SCREEN at y=-50.
    # Zero area, so nothing rasterises — and, more to the point, the host array
    # describes a shape 50 m below the camera while the producer draws one at the
    # origin. That is the honest shape of interop (the host copy is meaningless
    # once a foreign device owns the buffer), and it is a regression gate: every
    # CPU-bounds cull in the renderer must exempt an interop mesh, or the entry is
    # culled out of the G-buffer and the CUDA-written triangle never appears. An
    # array of zeros would pass by accident, because the origin is in view.
    pos = np.zeros((cap, 3), np.float32)
    pos[:, 1] = -50.0
    geom = tp.BufferGeometry()
    geom.set_attribute("position", pos)
    geom.set_attribute("normal", np.tile(np.float32([0, 0, 1]), (cap, 1)))
    # Present BEFORE arming, so the repaint phase below is a same-shape content
    # update — the case the record transplant must survive. Adding the
    # attribute after arming is the OTHER case (deliberate loud disable).
    geom.set_attribute("color", np.tile(np.float32([0.2, 0.8, 0.2]), (cap, 1)))
    mat = tp.MeshStandardMaterial()
    mat.color = 0xffffff
    mat.side = tp.Side.Double
    mesh = tp.Mesh(geom, mat)
    mesh.frustum_culled = False             # CPU bounds never see the GPU writes

    scene = tp.Scene()
    scene.background = 0x000000
    scene.add(mesh)
    scene.add(tp.AmbientLight(0xffffff, 3.0))
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    cam.position.set(0, 0, 3)
    cam.look_at(0, 0, 0)

    # Depth, not colour: it answers "did the geometry land" without depending on
    # how a one-triangle scene happens to shade.
    blank = vk_renderer.read_depth(scene, cam)          # also builds the record
    assert blank[H // 2, W // 2] > 50.0, "the degenerate tail drew something"
    # Poll, exactly as the API documents. The first call can legitimately return
    # None twice over: the BlasRecord does not exist until the mesh has been
    # rendered once, and an ordinary mesh's first record is built with PACKED
    # attributes, which no external producer can write — the renderer then
    # schedules an unpacked rebuild and asks to be called again. Three frames is
    # ample for both handoffs; anything more is a real failure, not a skip.
    handles = None
    for _ in range(3):
        handles = vk_renderer.enable_vertex_interop(mesh, lambda: None)
        if handles is not None:
            break
        vk_renderer.read_depth(scene, cam)              # let the rebuild land
    assert handles is not None,         "vertex interop never armed after 3 frames of polling"
    (pos_handle, pos_bytes), (nrm_handle, nrm_bytes) = handles
    assert pos_bytes >= cap * 12 and nrm_bytes >= cap * 12

    tri = pos.copy()
    tri[0], tri[1], tri[2] = (-1, -1, 0), (1, -1, 0), (0, 1, 0)
    ipos = VkInteropArray(pos_handle, pos_bytes, wp.vec3, cap, device)
    inrm = VkInteropArray(nrm_handle, nrm_bytes, wp.vec3, cap, device)
    try:
        def on_frame():
            ipos.array.assign(tri)
            inrm.array.assign(np.tile(np.float32([0, 0, 1]), (cap, 1)))
            wp.synchronize_device(device)   # MUST be synchronous — see the API doc

        # Re-arm with the real callback now that the imports exist (same
        # allocations, so the handles above stay valid).
        assert vk_renderer.enable_vertex_interop(mesh, on_frame) is not None
        drawn = vk_renderer.read_depth(scene, cam)
        assert drawn[H // 2, W // 2] == pytest.approx(3.0, abs=0.05), \
            "the CUDA-written triangle never reached the renderer's vertex buffer"

        # Repaint under interop. A same-count edit to a CPU-owned side
        # attribute (vertex color here) bumps the composite geomVersion, and
        # the eviction path used to rebuild the record from the STALE host
        # arrays — freeing exports CUDA still held imports of, dangling the
        # already-enqueued refit, and freezing the mesh at the parked
        # positions ("nothing moves after the color change"). The
        # record is transplanted now: the new colors land and
        # the producer's writes keep landing. Prove the latter by moving the
        # triangle AFTER the repaint and reading its new depth.
        # The eviction only ever ran on a frame that was structural for some
        # OTHER reason (the interop refit re-stamps geomVersion every frame,
        # so a lone side-edit is deferred until one), such as a
        # material+visibility flip in the same call as the repaint.
        # Recreate that: entry churn forces the full structural pass through
        # the eviction branch on the very frame the color version moved.
        churn = tp.Mesh(tp.BoxGeometry(0.1, 0.1, 0.1), tp.MeshStandardMaterial())
        churn.position.set(6.0, 0.0, 0.0)               # out of the camera's way
        scene.add(churn)
        geom.update_attribute("color", np.tile(np.float32([0.9, 0.1, 0.1]), (cap, 1)))
        vk_renderer.read_depth(scene, cam)              # the structural frame
        tri[0], tri[1], tri[2] = (-1, -1, 1), (1, -1, 1), (0, 1, 1)
        moved = vk_renderer.read_depth(scene, cam)
        assert moved[H // 2, W // 2] == pytest.approx(2.0, abs=0.05), \
            "producer writes stopped landing after a color repaint - the " \
            "interop registration did not survive the record transplant"
    finally:
        ipos.close()
        inrm.close()
        vk_renderer.disable_vertex_interop(mesh)


def test_pathtraced_lidar_sensor(vk_renderer):
    """The renderer's own lidar tracer, finally reachable from Python: full
    radiometric returns, live LidarParams, and deterministic replay."""
    skip_without_ray_tracing(vk_renderer)
    scene, cam = make_scene()                             # unit box at origin
    vk_renderer.render(scene, cam)                        # build the TLAS

    lid = tp.PathTracedLidarSensor(60.0, 64, 48, 50.0)    # depth-camera mode
    lid.position.set(0, 0, 3)                             # default pose faces -Z; the
    #                                                       unit box must subtend >100 beams
    r = lid.scan(vk_renderer)
    hits = r["return_no"] > 0
    assert r["position"].shape == (lid.beam_count, 3) and hits.sum() > 100
    assert (r["intensity"][hits] > 0.0).all() and (r["intensity"][hits] <= 1.0).all()
    assert (r["instance_id"][hits] >= 0).all()            # stable ids on surface hits

    # params are live state, not a copy: raising the detector threshold must
    # drop the grazing-attenuated returns (this knob was UNREACHABLE from
    # Python before). Tilt the box first -- head-on inside the reference
    # range every face pixel clamps to 1.0 and no threshold can bite.
    scene.children[0].rotation.y = 0.7
    vk_renderer.render(scene, cam)
    r_low = lid.scan(vk_renderer)
    lid.params.detector_threshold = 0.9
    r2 = lid.scan(vk_renderer)
    assert 0 < (r2["return_no"] > 0).sum() < (r_low["return_no"] > 0).sum()

    # Zero-noise scans of a static scene replay exactly.
    r3 = lid.scan(vk_renderer)
    assert np.array_equal(r2["position"], r3["position"])
    assert np.array_equal(r2["intensity"], r3["intensity"])

    # The raw beam-table entry point: one dispatch, arbitrary beams. This is
    # the multi-pose scoring path (12 poses as one table instead of 12
    # scans); here 64 parallel beams straight at the box.
    org = np.zeros((64, 3), np.float32)
    org[:, 2] = 3.0
    org[:, 0] = np.linspace(-0.3, 0.3, 64)
    dirs = np.tile(np.float32([0, 0, -1]), (64, 1))
    raw = vk_renderer.scan_lidar(org, dirs, tp.LidarParams())
    raw_hits = raw["return_no"] > 0
    assert raw_hits.sum() > 32 and (raw["intensity"][raw_hits] > 0).all()
    raw2 = vk_renderer.scan_lidar(org, dirs, tp.LidarParams())
    assert np.array_equal(raw["position"], raw2["position"])


def test_lidar_intensity_monotone_at_grazing(vk_renderer):
    """The Smith G regression gate. Without shadowing-masking the back-scatter
    specular is D*F/(4cos^2) and intensity CLIMBS back up past ~80 deg
    incidence (measured 0.017 at 55 deg but >0.16 at 85 on the old shader),
    handing every closed body a bright silhouette rim no shaping can remove.
    Post-fix the curve decays monotonically; the residual grazing intensity is
    the physical Fresnel sheen, so the gate is strictly-below, not zero."""
    skip_without_ray_tracing(vk_renderer)
    scene = tp.Scene()
    scene.background = 0x000000
    mat = tp.MeshStandardMaterial()
    mat.color = 0xffffff
    mat.roughness = 0.5
    panel = tp.Mesh(tp.PlaneGeometry(4.0, 4.0), mat)
    scene.add(panel)
    scene.add(tp.AmbientLight(0xffffff, 1.0))
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    cam.position.set(0, 0, 8)
    cam.look_at(0, 0, 0)

    lid = tp.PathTracedLidarSensor(10.0, 9, 9, 50.0)   # narrow pinhole grid
    lid.position.set(0, 0, 5.0)
    lid.params.detector_threshold = 0.0                # raw curve, no gating
    curve = []
    for deg in range(0, 90, 5):
        panel.rotation.y = math.radians(deg)
        vk_renderer.render(scene, cam)
        d = lid.scan(vk_renderer)
        hit = d["return_no"] > 0
        curve.append(float(d["intensity"][hit].mean()) if hit.any() else 0.0)
    tail = curve[11:]                                  # 55..85 deg
    assert all(tail[i + 1] <= tail[i] * 1.05 for i in range(len(tail) - 1)), \
        f"intensity not monotone past 55 deg: {tail}"
    assert curve[-1] < 0.5 * curve[11], \
        f"grazing not subdued vs 55 deg: {curve[-1]} vs {curve[11]}"


def test_event_camera_visualisation(vk_renderer):
    """The GPU DVS detector: pinned sensor resolution, a mono accumulator of
    that shape, and a moving edge that actually fires events."""
    scene, cam = make_scene()
    box = scene.children[0]
    vk_renderer.set_event_camera_params(threshold=0.15, decay=0.85)
    vk_renderer.set_event_camera_resolution(64, 48)
    vk_renderer.event_camera_enabled = True
    try:
        sw, sh = vk_renderer.event_camera_resolution
        assert (sw, sh) == (64, 48)
        viz = None
        for i in range(8):                      # ring latency + reference settle
            box.rotation.y = 0.35 * i
            vk_renderer.render(scene, cam)
            viz = vk_renderer.read_event_camera_visualisation()
        assert viz.shape == (sh, sw) and str(viz.dtype) == "uint8"
        assert int(viz.max()) > 128 or int(viz.min()) < 128, \
            "a spinning box fired no events (accumulator is flat mid-grey)"
    finally:
        vk_renderer.event_camera_enabled = False


def test_event_camera_subframe_timestamps(vk_renderer):
    """ESIM sub-frame stamps. With the microsecond clock driven every frame the
    detector places each threshold crossing where the log-intensity ramp between
    the previous sample and this one crosses its level, so a frame's events
    spread across the interval instead of piling onto one value -- and the
    packet comes back in time order."""
    scene, cam = make_scene()
    box = scene.children[0]
    vk_renderer.set_event_camera_resolution(64, 48)
    vk_renderer.event_camera_enabled = True
    dt_us = 16667                               # a 60 fps sim clock
    latest = 0
    try:
        stamps = []
        for i in range(16):
            latest = i * dt_us
            vk_renderer.set_event_camera_params(threshold=0.15, decay=0.85,
                                                frame_time_us=latest)
            box.rotation.y = 0.35 * i
            vk_renderer.render(scene, cam)
            if i < 8:                           # ring latency + reference settle
                continue
            ev, _ = vk_renderer.read_event_stream(max_events=200000)
            t = ev[:, 3]
            assert np.all(np.diff(t) >= 0), \
                "a read came back out of time order (the packet must be sorted)"
            stamps.append(t)
        t_all = np.concatenate(stamps)
        assert t_all.size and np.any(t_all % dt_us != 0), (
            f"{t_all.size} events, none of them stamped between two frame "
            "boundaries -- the sub-frame interpolation is not running")
        # Two frames of ring latency mean a read belongs to an EARLIER frame, so
        # the only bound worth asserting is that nothing ran ahead of the clock.
        assert int(t_all.max()) <= latest, \
            f"a stamp ({int(t_all.max())}) is ahead of the newest clock ({latest})"
    finally:
        vk_renderer.event_camera_enabled = False


# ── Zero-copy frames out (VulkanRenderer.enable_frame_interop) ───────────────
# Local-verification only, like the vertex-interop test above: no CI job has
# both Vulkan and CUDA, so these skip everywhere but a machine with an NVIDIA
# GPU and a CUDA torch.

def _cuda_torch():
    """torch, if it is installed AND has a CUDA device; else None."""
    if importlib.util.find_spec("torch") is None:
        return None
    import torch
    return torch if torch.cuda.is_available() else None


needs_cuda_torch = pytest.mark.skipif(_cuda_torch() is None,
                                      reason="needs torch with a CUDA device")

# A module-scoped canvas of its own so the interop fixture's exported frames
# are independent of the AOV tests' render cadence. Width must clear the
# Windows hidden-window minimum (~232 px, see W/H above) so the swapchain
# extent matches what was asked for and the exports are FW x FH exactly.
FW, FH = 320, 240


@pytest.fixture(scope="module")
def vk_frames():
    canvas = tp.Canvas("vk-frames", width=FW, height=FH, headless=True, vsync=False)
    renderer = tp.VulkanRenderer(canvas)
    renderer.render_scale = 1.0
    scene = tp.Scene()
    scene.background = 0x202830
    mat = tp.MeshStandardMaterial()
    mat.color = 0xff5533
    box = tp.Mesh(tp.BoxGeometry(), mat)
    scene.add(box)
    scene.add(tp.HemisphereLight(0xffffff, 0x404040, 1.0))
    sun = tp.DirectionalLight(0xffffff, 3.0)
    sun.position.set(3, 5, 2)
    scene.add(sun)
    cam = tp.PerspectiveCamera(55, FW / FH, 0.1, 100)
    cam.position.set(1.5, 1.5, 3.0)
    cam.look_at(0, 0, 0)
    renderer.render(scene, cam)          # the exports are sized from a real frame
    return renderer, scene, cam, box


def _host_aov(renderer, name, view):
    """One AOV of the last rendered frame, reinterpreted from its raw bytes."""
    raw = renderer.read_gbuffer_aov_raw(name, view)
    assert raw is not None, f"host readback of {name!r} failed"
    h, w = raw.shape[0], raw.shape[1]
    if name == "depth":
        return raw.view(np.float32).reshape(h, w)
    if name == "ids":
        return raw.view(np.uint32).reshape(h, w, 4)
    return raw.reshape(h, w, 4)          # albedo: RGBA8, already bytes


@needs_cuda_torch
@pytest.mark.parametrize("secondary", [False, True])
def test_frame_interop_is_bit_exact_with_the_host_readback(vk_frames, secondary):
    """The acceptance test: the same frame, read two ways, byte for byte.

    The zero-copy path copies the same images read_gbuffer_aov copies, so this
    is exact equality and not allclose -- any difference at all would mean the
    copy took the wrong slot, the wrong layout or the wrong stride.
    """
    from threepp.torch_frames import FrameTensors

    renderer, scene, cam, _ = vk_frames
    view = 0
    if secondary:
        cam2 = tp.PerspectiveCamera(60, 1.0, 0.1, 100)
        cam2.position.set(-2, 1, 2)
        cam2.look_at(0, 0, 0)
        view = renderer.add_view(cam2, 160, 160)
        assert view > 0
        renderer.render(scene, cam)      # the view's own G-buffer exists now

    channels = ("depth", "ids", "albedo")
    frames = FrameTensors(renderer, view, channels)
    try:
        assert set(frames.channels) == set(channels)
        renderer.render(scene, cam)
        assert frames.sync()
        # Cloned before the host readback, which is what a real consumer does
        # with a single-buffered export.
        got = {c: frames[c].clone().cpu().numpy() for c in channels}
        for c in channels:
            host = _host_aov(renderer, c, view)
            mine = got[c].astype(np.uint32) if c == "ids" else got[c]
            assert mine.shape == host.shape, c
            assert np.array_equal(mine, host), f"{c} differs from the host readback"
        # The frame really had content in it -- an all-zero comparison would
        # pass the equality above and prove nothing.
        assert int(got["ids"].astype(np.uint32).max()) > 0, "no geometry in the frame"
    finally:
        frames.close()
        if secondary:
            renderer.remove_view(view)


@needs_cuda_torch
def test_frame_interop_tensors_are_live_and_untorn(vk_frames):
    """The tensors track the renderer, frame after frame, with no tearing.

    UNTORN is the sharp half: every frame, the tensor equals that frame's host
    readback exactly. A copy that raced the frame it was recorded in would show
    up here as a partial image, intermittently, over several frames.

    LIVE is the other half: the ids change when the box turns. The stability
    check is a THRESHOLD, not equality -- the raster is TAA-jittered, so a
    static scene still flips the silhouette pixels between frames, and the ids
    attachment inherits that. What separates "static" from "moved" is how MANY
    pixels move: a jitter fringe is a percent or two, a rotating box is tens.
    """
    from threepp.torch_frames import FrameTensors

    torch = _cuda_torch()
    renderer, scene, cam, box = vk_frames
    frames = FrameTensors(renderer, 0, ("depth", "ids"))
    try:
        renderer.render(scene, cam)
        frames.sync()
        assert frames.depth.device.type == "cuda"

        def changed_fraction(a, b):
            return float((a != b).any(dim=-1).float().mean())

        prev = frames.ids.clone()
        static_max = 0.0
        for _ in range(3):               # static scene, static camera
            renderer.render(scene, cam)
            frames.sync()
            # Untorn: this frame's tensor IS this frame's host readback.
            host = _host_aov(renderer, "ids", 0)
            assert np.array_equal(frames.ids.clone().cpu().numpy().astype(np.uint32), host)
            static_max = max(static_max, changed_fraction(frames.ids, prev))
            prev = frames.ids.clone()
        assert static_max < 0.05, \
            f"{static_max:.1%} of ids pixels moved with nothing moving -- that is " \
            "more than the sub-pixel jitter fringe"

        before_depth = frames.depth.clone()
        box.rotation.y = 0.9             # now move something
        for _ in range(2):
            renderer.render(scene, cam)
            frames.sync()
        moved = changed_fraction(frames.ids, prev)
        assert moved > 4 * max(static_max, 1e-3), \
            f"the box turned and only {moved:.1%} of ids pixels changed -- the " \
            "tensor is not live"
        assert not torch.equal(frames.depth, before_depth)
    finally:
        box.rotation.y = 0.0
        frames.close()


@needs_cuda_torch
def test_frame_interop_is_disabled_by_a_reallocation(vk_frames, capfd):
    """render_scale reallocates the G-buffer, and the renderer disables
    interop rather than freeing images CUDA has imported. The consumer sees a
    warning, nothing crashes, and re-arming gives fresh (smaller) exports."""
    from threepp.torch_frames import FrameTensors

    renderer, scene, cam, _ = vk_frames
    frames = FrameTensors(renderer, 0, ("depth",))
    full_h, full_w = tuple(frames.depth.shape)
    try:
        renderer.render(scene, cam)
        frames.sync()
        assert not frames.stale
        capfd.readouterr()               # drop everything up to here
        renderer.render_scale = 0.5
        renderer.render(scene, cam)      # the deferred realloc lands here
        err = capfd.readouterr().err
        assert "frame interop disabled" in err, \
            "no invalidation warning was printed; stderr was:\n" + err
        # And the consumer sees it without having to read stderr.
        assert frames.stale and not renderer.frame_interop_active(0)
        # Still no crash: the fence wait and the teardown both behave.
        assert renderer.sync_frame_interop()
    finally:
        frames.close()

    # Re-arming after the reallocation works, and reports the NEW extent.
    again = FrameTensors(renderer, 0, ("depth",))
    try:
        h, w = tuple(again.depth.shape)
        assert h < full_h and w < full_w, (h, w, full_h, full_w)
        renderer.render(scene, cam)
        assert again.sync()
    finally:
        again.close()
        renderer.render_scale = 1.0
        renderer.render(scene, cam)


def test_probe_cascades_follow_the_camera_and_keep_their_slots(vk_renderer):
    """Cascades are opt-in (probe_cascades): without them a scene too large for one
    probe grid keeps the scene fit, however coarse. With them it gets camera-centred
    cascades (ProbeGI::Layout::Cascades): the finest window is 1 m probes around the
    camera, it moves by whole cells once the camera leaves its middle cell, and the
    move is toroidal: the slots the window keeps hold the same world cells and the
    same history byte for byte, only the entering slots are reset
    (probe_update.comp's scroll mode). probe_grid reports the finest window."""
    skip_without_ray_tracing(vk_renderer)
    if os.environ.get("THREEPP_VK_PROBE_CASCADES"):
        pytest.skip("THREEPP_VK_PROBE_CASCADES pins the cascade count")
    r = vk_renderer
    assert r.probe_cascades == 0, "cascades are off unless asked for"
    try:
        _probe_cascades_follow_the_camera(r)
    finally:
        r.probe_cascades = 0  # the session's renderer goes back to the scene fit


def _probe_cascades_follow_the_camera(r):
    scene = tp.Scene()
    ground = tp.Mesh(tp.PlaneGeometry(2000.0, 2000.0), tp.MeshStandardMaterial())
    ground.rotation.x = -math.pi / 2
    scene.add(ground)
    for i in range(6):
        box = tp.Mesh(tp.BoxGeometry(3.0, 3.0, 3.0), tp.MeshStandardMaterial())
        box.position.set(i * 7.0 - 15.0, 1.5, -6.0)
        scene.add(box)
    sun = tp.DirectionalLight(tp.Color(1.0, 1.0, 1.0), 3.0)
    sun.position.set(30.0, 80.0, 20.0)
    scene.add(sun)
    camera = tp.PerspectiveCamera(50.0, W / H, 0.1, 500.0)
    camera.position.set(0.0, 2.0, 12.0)
    camera.look_at(0.0, 1.0, 0.0)
    r.probe_gi = True
    for _ in range(3):
        r.render(scene, camera)
    fit = r.probe_grid()
    assert fit is not None
    assert max(fit["spacing"]) > 10.0, f"without cascades a 2 km ground is one scene-fit grid; spacing {fit['spacing']}"
    r.probe_cascades = 3
    assert r.probe_cascades == 3
    for _ in range(120):  # the grid's warm-up (ProbeGI::kWarmupFrames)
        r.render(scene, camera)
    g0 = r.probe_grid()
    assert g0 is not None
    sp, dims = np.array(g0["spacing"]), np.array(g0["dims"])
    assert np.allclose(sp, 1.0), f"a 2 km ground is far beyond the scene fit; finest cascade spacing {sp}"
    origin0, sh0 = np.array(g0["origin"]), np.array(g0["sh"])
    hist0 = sh0[:, 1, 3]
    assert (hist0 > 0).all(), "every slot of the finest window updated at least once in 120 frames"

    # A step inside the middle cell does not move the window.
    camera.position.x += 0.3
    r.render(scene, camera)
    assert np.allclose(r.probe_grid()["origin"], origin0)

    # Ten cells in +x: the window follows, kept slots keep their data, the ten
    # entering columns are reset (history 0, or 1 where this frame's update
    # window already refreshed them: at most 2048 probes per cascade per frame).
    camera.position.x += 10.0
    r.render(scene, camera)
    g2 = r.probe_grid()
    origin2, sh2 = np.array(g2["origin"]), np.array(g2["sh"])
    assert np.allclose(origin2 - origin0, [10.0, 0.0, 0.0], atol=1e-4), origin2 - origin0
    base0 = np.rint(origin0 / sp - 0.5).astype(int)
    base2 = np.rint(origin2 / sp - 0.5).astype(int)
    idx = np.arange(int(dims.prod()))
    slot = np.stack([idx % dims[0], (idx // dims[0]) % dims[1], idx // (dims[0] * dims[1])], 1)
    cell = base2 + np.mod(slot - base2, dims)  # the world cell each slot holds now
    entered = cell[:, 0] >= base0[0] + dims[0]
    assert entered.sum() == 10 * dims[1] * dims[2]
    hist2 = sh2[:, 1, 3]
    fresh = hist2[entered]
    assert (fresh <= 1.0).all(), "an entering slot still carries history from its old world cell"
    assert (fresh == 0.0).sum() >= entered.sum() - 2048
    kept = ~entered
    assert (hist2[kept] >= hist0[kept]).all() and (hist2[kept] <= hist0[kept] + 2).all()
    untouched = kept & (hist2 == hist0)
    assert untouched.sum() > 0
    assert np.array_equal(sh2[untouched], sh0[untouched]), "a kept slot's store changed without an update"


def _shadow_scene():
    """A ground plane, a tall box on it and a sun at a slant, seen from 12 m:
    the box's ray-traced shadow covers a good share of the ground."""
    scene = tp.Scene()
    scene.background = 0x202830
    ground = tp.Mesh(tp.PlaneGeometry(40, 40), tp.MeshStandardMaterial())
    ground.rotation.x = -math.pi / 2
    scene.add(ground)
    box = tp.Mesh(tp.BoxGeometry(1.5, 4.0, 1.5), tp.MeshStandardMaterial())
    box.position.set(0, 2.0, 0)
    scene.add(box)
    sun = tp.DirectionalLight(0xffffff, 3.0)
    sun.position.set(-4, 6, 0)
    scene.add(sun)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 200)
    cam.position.set(2.0, 9.0, 8.0)
    cam.look_at(2.5, 0, 0)
    return scene, cam, box


def _settled_rgb(renderer, scene, cam, frames=30):
    img = None
    for _ in range(frames):
        img = renderer.render_aov(scene, cam, "rgb")
    return img.astype(np.float32).mean(axis=2)


class _ShadowProbe:
    """Tells a frame with the box's shadow from one without by the pixels that
    differ between the two references (the shadow on the ground)."""

    def __init__(self, renderer, scene, cam, with_shadow, without_shadow):
        self.r, self.scene, self.cam = renderer, scene, cam
        self.mask = np.abs(without_shadow - with_shadow) > 20.0
        assert self.mask.sum() > 200, "the shadow covers too few pixels to tell"
        self.dark = float(with_shadow[self.mask].mean())
        self.bright = float(without_shadow[self.mask].mean())

    def shadowed(self):
        v = float(_settled_rgb(self.r, self.scene, self.cam)[self.mask].mean())
        assert abs(v - self.dark) < 0.25 * (self.bright - self.dark) or                abs(v - self.bright) < 0.25 * (self.bright - self.dark), (v, self.dark, self.bright)
        return abs(v - self.dark) < abs(v - self.bright)


def test_ray_shadow_lod_knobs_drop_and_restore_the_shadow(vk_renderer):
    """Object3D.ray_shadow_distance: an instance wholly past it from the eye
    casts no ray-traced shadow (the box stays drawn, the ground behind it
    lights up); ray_cast_shadow False does the same at any distance, and under
    a Camera, where geometry casts none by default, True brings it back."""
    skip_without_ray_tracing(vk_renderer)
    scene, cam, box = _shadow_scene()
    assert box.ray_shadow_distance == 0.0 and box.ray_shadow_from == 0.0 and box.ray_cast_shadow is None
    assert box.ray_shadow_stand_in is False
    with_shadow = _settled_rgb(vk_renderer, scene, cam)
    box.ray_shadow_distance = 2.0  # the box's bounds are ~10 m from the eye
    probe = _ShadowProbe(vk_renderer, scene, cam, with_shadow, _settled_rgb(vk_renderer, scene, cam))
    box.ray_shadow_distance = 100.0
    assert probe.shadowed()
    box.ray_shadow_distance = 0.0
    box.ray_cast_shadow = False
    assert not probe.shadowed()
    box.ray_cast_shadow = None
    assert probe.shadowed()
    # Inherited: the nearest ancestor that sets a knob decides.
    group = tp.Group()
    scene.remove(box)
    group.add(box)
    scene.add(group)
    group.ray_shadow_distance = 2.0
    assert not probe.shadowed()
    group.ray_shadow_distance = 0.0
    assert probe.shadowed()
    # Under a Camera node: no ray shadow unless opted in.
    holder = tp.PerspectiveCamera()
    group.remove(box)
    holder.add(box)
    scene.add(holder)
    assert not probe.shadowed()
    box.ray_cast_shadow = True
    assert probe.shadowed()


def _picture_in(scene):
    """A flat picture as a far tree has one, a blended quad across the middle of _shadow_scene's box."""
    mat = tp.MeshStandardMaterial()
    mat.map = tp.data_texture(np.full((4, 4, 4), 255, np.uint8), srgb=True)
    mat.transparent = True
    mat.side = tp.Side.Double
    picture = tp.Mesh(tp.PlaneGeometry(1.5, 4.0), mat)
    picture.rotation.y = -math.pi / 2
    picture.position.set(0, 2.0, 0)
    scene.add(picture)
    return picture


def _on_picture(renderer, scene):
    """The light in the middle of the picture (linear, 1 = white)."""
    side = tp.PerspectiveCamera(40, W / H, 0.1, 200)
    side.position.set(-9.0, 3.0, 3.0)
    side.look_at(0, 2.0, 0)
    img = _settled_rgb(renderer, scene, side) / 255.0
    h, w = img.shape
    img = img[int(h * 0.45):int(h * 0.55), int(w * 0.48):int(w * 0.52)]
    return float(np.where(img > 0.04045, ((img + 0.055) / 1.055) ** 2.4, img / 12.92).mean())


def test_a_hidden_level_goes_on_casting_for_the_picture_in_its_place(vk_renderer):
    """Object3D.ray_shadow_stand_in: a level that its fade takes out still casts, so the ground
    keeps its shade where a flat picture, which casts none, takes over from a model. The
    picture is not darkened by the model it stands for, at no share of the crossfade."""
    skip_without_ray_tracing(vk_renderer)
    scene, cam, box = _shadow_scene()
    with_shadow = _settled_rgb(vk_renderer, scene, cam)
    box.set_fade(0.0)
    probe = _ShadowProbe(vk_renderer, scene, cam, with_shadow, _settled_rgb(vk_renderer, scene, cam))
    box.ray_shadow_stand_in = True
    assert probe.shadowed()
    box.set_fade(0.0, True)        # the side that has yet to come in
    assert not probe.shadowed()
    box.set_fade(0.0)
    box.ray_shadow_distance = 4.0  # beyond that it casts none, hidden or not (its bounds are ~10 m from the eye)
    assert not probe.shadowed()
    box.ray_shadow_distance = 0.0
    box.ray_shadow_stand_in = False
    assert not probe.shadowed()
    scene.ray_shadow_stand_in = True    # read off the nearest ancestor that sets it
    assert probe.shadowed()
    scene.ray_shadow_stand_in = False

    # The box's side is turned as the picture is, and as white: lit alike they look alike, so a
    # crossfade between them shows nothing. The box casts whole down to a half.
    picture = _picture_in(scene)
    box.visible = False
    alone = _on_picture(vk_renderer, scene)
    box.visible = True
    box.ray_shadow_stand_in = True
    for share in (0.9, 0.6, 0.4, 0.1):
        box.set_fade(share)
        picture.set_fade(1.0 - share, True)
        assert _on_picture(vk_renderer, scene) == pytest.approx(alone, rel=0.1), share


@pytest.mark.parametrize("light", ["sun", "lamp", "rect light", "glowing panel"])
def test_a_picture_is_shaded_by_the_hidden_models_round_it_and_not_by_its_own(vk_renderer, light):
    """A flat picture lies inside the model that casts for it. Whatever lights it passes that
    model, and the next one keeps it off as it does where it is drawn."""
    skip_without_ray_tracing(vk_renderer)
    scene, _, box = _shadow_scene()
    scene.remove(scene.children[2])                  # its sun
    picture = _picture_in(scene)
    picture.material.roughness = 0.5                 # an emitter has a highlight of its own on it
    at = (-8.0, 5.0, 0.0)
    if light == "sun":
        lamp = tp.DirectionalLight(0xffffff, 2.0)
    elif light == "lamp":
        lamp = tp.PointLight(0xffffff, 10.0)
    elif light == "rect light":
        lamp = tp.RectAreaLight(0xffffff, 10.0, 2.0, 2.0)
    else:
        lamp = tp.Mesh(tp.PlaneGeometry(2.0, 2.0), tp.MeshStandardMaterial())
        lamp.material.emissive = 0xffffff
        lamp.material.emissive_intensity = 30.0
        lamp.material.side = tp.Side.Double
    lamp.position.set(*at)
    if light != "sun":
        lamp.look_at(0.0, 2.0, 0.0)
    scene.add(lamp)

    box.visible = False
    alone = _on_picture(vk_renderer, scene)
    box.visible = True
    box.set_fade(0.0)
    box.ray_shadow_stand_in = True
    own = _on_picture(vk_renderer, scene)
    other = tp.Mesh(box.geometry, tp.MeshStandardMaterial())
    other.position.set(-4.8, 3.8, 0.0)               # on the way to the light
    other.set_fade(0.0)
    other.ray_shadow_stand_in = True
    scene.add(other)
    shaded = _on_picture(vk_renderer, scene)
    other.set_fade(1.0)
    drawn = _on_picture(vk_renderer, scene)
    assert 0.1 < alone < 0.95 and drawn < 0.3 * alone, (alone, drawn)    # the lit ground still throws light on it
    assert own == pytest.approx(alone, rel=0.03), (alone, own)
    assert shaded == pytest.approx(drawn, rel=0.15), (drawn, shaded)


@pytest.mark.parametrize("how", ["grows", "sways"])
def test_a_picture_stays_lit_when_its_own_hidden_model_reaches_farther(vk_renderer, how):
    """A picture's shadow ray begins beyond the largest hidden model. That is measured anew when
    the model's points are changed in place, and counts how far the wind can lean it."""
    skip_without_ray_tracing(vk_renderer)
    scene, _, box = _shadow_scene()
    sun = scene.children[2]
    sun.position.set(-8.0, 1.5, 0.0)                 # low, its light keeps to the model's height
    sun.intensity = 1.0
    _picture_in(scene)
    scene.remove(box)
    model = tp.InstancedMesh(tp.BoxGeometry(1.5, 4.0, 1.5), tp.MeshStandardMaterial(), 1)
    model.set_matrices(np.array([[[1, 0, 0, 0], [0, 1, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]]], np.float32))
    model.set_fades(np.zeros(1, np.float32))
    model.ray_shadow_stand_in = True
    scene.add(model)
    before = _on_picture(vk_renderer, scene)
    if how == "grows":
        points = np.array(model.geometry.get_attribute("position"), np.float32).reshape(-1, 3)
        model.geometry.update_attribute("position", points * np.float32([5.0, 1.0, 1.0]))    # its side is 3.75 m off now
    else:
        model.sway = tp.InstanceSway(lean=1.5, pivot=tp.Vector3(0.0, -2.0, 0.0))
        scene.wind = tp.SceneWind((-1.0, 0.0), 1.0, 3.0)
    after = _on_picture(vk_renderer, scene)
    assert 0.1 < before < 0.95 and after == pytest.approx(before, rel=0.05)


def test_what_keeps_the_sky_off_the_ground(vk_renderer):
    """On the first steps of its way out a level is all but wholly drawn. Object3D.ray_shadow_stand_in
    makes it a stand-in from there on for the lights' rays; the sky's go on meeting it, so the
    ground under it does not light up of a sudden. A proxy, which casts for a finer level and is
    never drawn (ray_shadow_from), is in the way of the sky's rays too."""
    skip_without_ray_tracing(vk_renderer)
    scene, cam, box = _shadow_scene()
    scene.remove(scene.children[2])                  # no sun: the sky alone
    scene.environment = scene.background = tp.float_texture(np.full((32, 64, 3), 0.5, np.float32))
    scene.remove(box)
    box = tp.Mesh(tp.BoxGeometry(6.0, 0.4, 6.0), tp.MeshStandardMaterial())     # a roof, its under side 1.2 m up
    box.material.color = 0x101010                    # a white one would hand on all the light it keeps off
    box.position.y = 1.4
    scene.add(box)
    cam.position.set(0.0, 0.9, 9.0)
    cam.look_at(0.0, 0.0, 0.0)                       # the ground in the middle of its shade

    def under_it():
        img = _settled_rgb(vk_renderer, scene, cam, 24)
        h, w = img.shape
        return float(img[int(h * 0.48):int(h * 0.52), int(w * 0.4):int(w * 0.6)].mean())

    drawn = under_it()
    box.ray_shadow_stand_in = True
    box.set_fade(0.95)
    begun = under_it()
    box.ray_shadow_stand_in = False
    box.set_fade(0.0)
    open_ground = under_it()
    box.ray_shadow_from = 2.0
    proxy = under_it()
    assert open_ground > 1.3 * drawn, (drawn, open_ground)
    assert begun == pytest.approx(drawn, rel=0.04), (drawn, begun, open_ground)
    assert proxy == pytest.approx(drawn, rel=0.06), (drawn, proxy, open_ground)


def test_a_hidden_caster_is_in_no_mirror_and_no_lidar_scan(vk_renderer):
    """What Object3D.ray_shadow_stand_in keeps for the lights' shadow rays is not there for
    anything else that traces."""
    skip_without_ray_tracing(vk_renderer)
    scene, cam, box = _shadow_scene()
    mirror = scene.children[0].material
    mirror.metalness, mirror.roughness = 1.0, 0.0    # it has no diffuse, so no shadow shows on it
    org = np.zeros((32, 3), np.float32)
    org[:, 0], org[:, 1], org[:, 2] = np.linspace(-0.5, 0.5, 32), 2.0, 6.0
    ahead = np.tile(np.float32([0, 0, -1]), (32, 1))

    def seen():
        img = _settled_rgb(vk_renderer, scene, cam)
        return img, int((vk_renderer.scan_lidar(org, ahead, tp.LidarParams())["return_no"] > 0).sum())

    drawn, returns = seen()
    assert returns == 32
    box.visible = False
    without, returns = seen()
    assert returns == 0 and np.abs(drawn - without).mean() > 2.0
    box.visible = True
    box.set_fade(0.0)
    box.ray_shadow_stand_in = True
    hidden, returns = seen()
    assert returns == 0 and np.abs(hidden - without).mean() < 0.3


def test_noise_in_a_metalness_map_traces_no_reflections(vk_renderer):
    """glTF's usual material is metalness 1 times a map, and a JPEG's "not metal" is a few
    255ths, not 0. A rough floor of that is no metal: no reflection ray leaves it. A rough
    metal's is traced at every roughness."""
    r = vk_renderer
    skip_without_ray_tracing(r)
    cam = tp.PerspectiveCamera(50, W / H, 0.1, 100)
    cam.position.set(0.0, 3.0, 0.1)
    cam.look_at(0.0, 0.0, 0.0)                           # the floor fills the picture

    def reflections(value):
        scene = tp.Scene()
        scene.background = 0x8090a0
        scene.add(tp.HemisphereLight(0xffffff, 0x404040, 1.0))
        mat = tp.MeshStandardMaterial()
        mat.color = 0x808080
        mat.roughness = mat.metalness = 1.0
        mat.metalness_map = tp.data_texture(np.full((4, 4, 4), (0, 255, value, 255), np.uint8), srgb=False)
        floor = tp.Mesh(tp.PlaneGeometry(20, 20), mat)
        floor.rotation.x = -np.pi / 2
        scene.add(floor)
        for _ in range(8):                               # the counts are those of a frame or two ago
            r.render(scene, cam)
        assert r.frame_timings["rays_total"] > 0
        return r.frame_timings["rays_reflections"] / (W * H)

    r.count_rays = True
    try:
        rays = {value: reflections(value) for value in (0, 3, 255)}
    finally:
        r.count_rays = False
    assert rays[0] == 0 and rays[3] == 0, rays
    assert rays[255] > 0.4, rays                         # every other pixel where the history holds the rest


def test_what_lies_close_behind_solid_glass_is_seen(vk_renderer):
    """The ray out of a solid's far face goes on from right behind it. It went on 2 mm further,
    so a table closer than that to the glass on it was passed, and drew black (or grey-brown,
    in blotches where the probes knew the inside of the table to be closed)."""
    r = vk_renderer
    skip_without_ray_tracing(r)
    cam = tp.PerspectiveCamera(30, W / H, 0.01, 20)
    cam.position.set(0.0, 0.35, 0.2)
    cam.look_at(0.0, 0.0, 0.0)

    sky = tp.float_texture(np.full((32, 64, 3), 0.7, np.float32))

    def table_through(*layers):
        """The table's mean colour through slabs of water, (gap under it, thickness) in m, from the table up."""
        scene = tp.Scene()
        scene.environment = scene.background = sky
        wood = tp.MeshStandardMaterial()
        wood.color = 0xb08b63
        table = tp.Mesh(tp.BoxGeometry(2.0, 0.04, 2.0), wood)
        table.position.y = -0.02
        scene.add(table)
        y = 0.0
        for gap, thickness in layers:
            water = tp.MeshPhysicalMaterial()
            water.color = 0xffffff
            water.roughness = 0.0
            water.transmission = 1.0
            water.ior = 1.333
            water.thickness = thickness
            slab = tp.Mesh(tp.BoxGeometry(0.4, thickness, 0.4), water)
            slab.position.y = y + gap + 0.5 * thickness
            scene.add(slab)
            y += gap + thickness
        for _ in range(12):
            r.render(scene, cam)
        return r.read_pixels()[90:150, 110:210, :3].reshape(-1, 3).mean(0)

    clear = table_through((4e-3, 6e-3))                   # nothing within the old step
    assert clear.min() > 40, clear
    for gap in (2e-5, 3e-4, 1e-3):
        seen = table_through((gap, 6e-3))
        assert np.abs(seen - clear).max() < 10, (gap, seen, clear)

    # ... and the ray into a second, thin one from the air between them.
    clear = table_through((4e-3, 6e-3), (4e-3, 6e-3))
    seen = table_through((3e-4, 8e-4), (3e-4, 6e-3))
    assert np.abs(seen - clear).max() < 10, (seen, clear)


def test_ambient_light_is_the_same_through_glass_and_in_a_mirror(vk_renderer):
    """The probes hold no ambient light, so a hit seen through glass or in a mirror adds it by
    how open the sky is there. That was the ratio of the probes' light to the environment's, 0
    without an environment (black behind every glass), and in a mirror nothing was added at all."""
    r = vk_renderer
    skip_without_ray_tracing(r)

    def wall(seen, place):
        """The wall's mean colour, seen directly, through a pane, through a solid slab or in a mirror."""
        scene = tp.Scene()
        scene.background = 0x000000
        scene.add(tp.AmbientLight(0xffffff, 1.0))

        def box(size, pos, color=0x909090, rough=0.9, metal=0.0):
            m = tp.MeshStandardMaterial()
            m.color, m.roughness, m.metalness = color, rough, metal
            b = tp.Mesh(tp.BoxGeometry(*size), m)
            b.position.set(*pos)
            scene.add(b)

        box((6.0, 6.0, 0.4), (0.0, 0.0, -0.2), 0xb08b63)
        if place == "porch":
            box((6.0, 0.2, 2.5), (0.0, 1.0, 1.25))
        if place == "room":
            for size, pos in (((8.0, 0.3, 12.0), (0.0, 3.2, 5.0)), ((8.0, 0.3, 12.0), (0.0, -3.2, 5.0)),
                              ((0.3, 7.0, 12.0), (3.2, 0.0, 5.0)), ((0.3, 7.0, 12.0), (-3.2, 0.0, 5.0)),
                              ((8.0, 8.0, 0.3), (0.0, 0.0, 10.2))):
                box(size, pos)
        cam = tp.PerspectiveCamera(30, W / H, 0.1, 100)
        cam.position.set(0.0, 0.0, 6.0)
        cam.look_at(0.0, 0.0, 0.0)
        if seen in ("pane", "slab"):
            g = tp.MeshPhysicalMaterial()
            g.color, g.roughness, g.transmission, g.ior = 0xffffff, 0.0, 1.0, 1.333
            g.thickness = 0.0 if seen == "pane" else 0.3
            pane = tp.Mesh(tp.BoxGeometry(4.0, 4.0, 0.02 if seen == "pane" else 0.3), g)
            pane.position.z = 4.0
            scene.add(pane)
        if seen == "mirror":
            box((4.0, 4.0, 0.1), (0.0, 0.0, 7.05), 0xffffff, 0.0, 1.0)
            cam.position.set(0.0, 0.0, 4.0)
            cam.look_at(0.0, 0.0, 7.0)
        for _ in range(32):
            r.render(scene, cam)
        return r.read_pixels()[112:128, 152:168, :3].reshape(-1, 3).mean(0)

    lit = {}
    for place in ("open", "porch", "room"):
        direct = lit[place] = wall("bare", place)
        for seen in ("pane", "slab", "mirror"):
            got = wall(seen, place)
            assert np.abs(got - direct).max() < 6, (place, seen, got, direct)
    assert lit["open"].min() > 40, lit                       # lit in the open,
    assert 10 < (lit["open"] - lit["porch"])[0], lit         # less so under a roof,
    assert lit["room"].max() < 3, lit                        # and not in a closed room
    r.deferred_ao = False                                    # but for ambient occlusion off: lit there too
    try:
        for seen in ("bare", "pane", "mirror"):
            got = wall(seen, "room")
            assert np.abs(got - lit["open"]).max() < 6, (seen, got, lit)
    finally:
        r.deferred_ao = True


def test_half_res_fog_march_lights_the_haze_as_the_full_res_one(vk_renderer):
    """fog_march_half_res changes the cost of the sun's glow in the haze, not its
    brightness: in thin haze under a low sun ahead, the sky, distant land, the sea
    just under the horizon and the sky seen through gaps a pixel or two wide match
    the full-resolution march.
    The sky is the case to watch: its leg has no end, so the half-res pass has to
    march it, and the shade to find it again, as far as the air carries light."""
    r = vk_renderer
    skip_without_ray_tracing(r)

    def dark(w, h, d, x, y, z):
        mat = tp.MeshStandardMaterial()
        mat.color = 0x050505
        mat.roughness = 1.0
        mesh = tp.Mesh(tp.BoxGeometry(w, h, d), mat)
        mesh.position.set(x, y, z)
        scene.add(mesh)

    scene = tp.Scene()
    scene.background = 0x000000                          # the haze is all the light there is
    sun = tp.DirectionalLight(0xffffff, 1.5)
    sun.position.set(0.0, 400.0, -900.0)
    scene.add(sun)
    dark(40000, 2, 40000, 0, -1, 0)
    dark(2400, 1200, 200, -1800, 600, -5000)             # land 5 km off, the left half's middle
    for i in range(12):                                  # slats 20 m off, the sky between them
        dark(0.12, 8.0, 0.12, 3.0 + 0.3 * i, 5.0, -20.0)
    cam = tp.PerspectiveCamera(50, W / H, 0.1, 100000)
    cam.position.set(0.0, 3.4, 0.0)
    cam.look_at(0.0, 5.4, -20.0)
    project = cam.projection_matrix.to_numpy() @ cam.matrix_world_inverse.to_numpy()

    def patch(x0, y0, x1, y1, z):
        """The pixels between two corners of a rectangle facing the camera at z."""
        (u0, v1), (u1, v0) = [((c[0] / c[3] * 0.5 + 0.5) * W, (0.5 - c[1] / c[3] * 0.5) * H)
                              for c in (project @ np.array([x, y, z, 1.0]) for x, y in ((x0, y0), (x1, y1)))]
        assert 0 <= u0 < u1 - 4 <= W and 0 <= v0 < v1 - 4 <= H, (u0, v0, u1, v1)
        return slice(int(v0), int(v1)), slice(int(u0), int(u1))

    patches = {"low sky": patch(-1.0, 4.0, 1.5, 5.5, -20.0),
               "high sky": patch(-1.0, 10.0, 1.5, 12.0, -20.0),
               "land": patch(-2400.0, 300.0, -1200.0, 1000.0, -4900.0),
               "far sea": patch(-1.0, 2.6, 1.5, 3.2, -20.0),
               "sky between slats": patch(3.1, 4.5, 6.2, 8.0, -20.0)}

    def glow(half):
        r.fog_march_half_res = half
        r.reset_temporal_history()
        seen = np.zeros((H, W))
        for frame in range(40):
            r.render(scene, cam)
            if frame >= 8:
                seen += r.read_pixels()[..., :3].astype(np.float64).mean(axis=2) / 32
        return {name: float(seen[p].mean()) for name, p in patches.items()}

    anisotropy = r.fog_anisotropy
    try:
        r.fog_anisotropy = 0.6
        for density, falloff in ((1.5e-4, 400.0), (3e-3, 60.0)):  # the air carries light 40 km, then 2 km
            r.set_height_fog(density=density, base_y=0.0, falloff=falloff, noise_amount=0.0)
            full, half = glow(False), glow(True)
            assert min(full.values()) > 12.0 and max(full.values()) < 240.0, f"the glow is out of range: {full}"
            for name in patches:
                assert half[name] == pytest.approx(full[name], rel=0.04), (density, name, full, half)
    finally:
        r.fog_march_half_res = False
        r.fog_anisotropy = anisotropy
        r.disable_height_fog()


def test_fog_glow_is_the_same_at_the_edge_of_a_wide_picture(vk_renderer):
    """What a lamp gives the fog along one line of sight does not depend on where in the
    picture that line is: the froxel slices are cut square to the view axis, and the way
    through one is longer off it."""
    r = vk_renderer
    scene = tp.Scene()
    scene.background = 0x000000
    lamp = tp.PointLight(0xffffff, 60.0)
    lamp.position.set(0, 4, -12)
    scene.add(lamp)
    half = np.tan(np.radians(50.0)) * W / H              # of the picture's width, at 1 m

    def glow(turn):
        cam = tp.PerspectiveCamera(100, W / H, 0.1, 1000)
        cam.look_at(float(np.sin(turn)), 0.0, float(-np.cos(turn)))
        r.reset_temporal_history()
        for _ in range(20):
            r.render(scene, cam)
        x = int((0.5 - 0.5 * np.tan(turn) / half) * W)   # where the line down -z is
        img = r.read_pixels()[..., :3].astype(np.float64) / 255.0
        return float((img[H // 2 - 4:H // 2 + 4, x - 4:x + 4] ** 2.2).mean())

    try:
        r.set_height_fog(density=0.03, base_y=0.0, falloff=1e6, noise_amount=0.0)
        middle, edge = glow(0.0), glow(float(np.arctan(0.9 * half)))
        assert middle > 0.005, "the fog does not glow"
        assert edge == pytest.approx(middle, rel=0.08), (middle, edge)
    finally:
        r.disable_height_fog()


def test_a_setting_sun_stays_behind_an_overcast(vk_renderer):
    """Under a closed cloud deck a wall facing the sun is dark for a sun well up and for one
    just over the horizon alike."""
    r = vk_renderer

    def wall(elevation, clouds):
        scene = tp.Scene()
        scene.background = 0x000000
        sun = tp.DirectionalLight(0xffffff, 1.5)
        sun.position.set(0.0, 1000.0 * np.sin(np.radians(elevation)), 1000.0 * np.cos(np.radians(elevation)))
        scene.add(sun)
        mat = tp.MeshStandardMaterial()
        mat.roughness = 1.0
        mesh = tp.Mesh(tp.PlaneGeometry(40, 40), mat)
        mesh.position.y = 10.0
        scene.add(mesh)
        cam = tp.PerspectiveCamera(50, W / H, 0.1, 1000)
        cam.position.set(0, 10, 14)
        cam.look_at(0, 10, 0)
        if clouds:
            r.set_clouds(coverage=1.0, density=2.0, bottom_y=600.0, top_y=1400.0)
        else:
            r.disable_clouds()
        r.reset_temporal_history()
        for _ in range(8):
            r.render(scene, cam)
        return float(r.read_pixels()[H // 2 - 10:H // 2 + 10, W // 2 - 10:W // 2 + 10, :3].mean())

    try:
        for elevation in (6.0, 2.0, 0.5):
            clear, overcast = wall(elevation, False), wall(elevation, True)
            assert clear > 60.0, (elevation, clear)
            assert overcast < 0.2 * clear, (elevation, clear, overcast)
    finally:
        r.disable_clouds()


def test_scene_fog_is_air_under_an_explicit_height_fog(vk_renderer):
    """scene.fog under an explicit height fog stays in the medium as uniform air
    (GpuFogUbo::hfAir) instead of being dropped: a wall 300 m off and far above a
    ground mist fades as it does under scene.fog alone, where the mist alone
    leaves it clear. The air's sun glow is the environment sky's own, so a sun in
    front of the camera does not veil the sky in the medium's colour."""
    r = vk_renderer
    scene = tp.Scene()
    scene.background = tp.Color(0.30, 0.45, 0.80)
    scene.add(tp.HemisphereLight(0xffffff, 0x404040, 1.5))
    mat = tp.MeshStandardMaterial()
    mat.color = tp.Color(0.9, 0.08, 0.08)
    mat.roughness = 1.0
    wall = tp.Mesh(tp.BoxGeometry(400.0, 120.0, 2.0), mat)
    wall.position.set(0.0, 60.0, -300.0)                 # 0 .. 120 m high, the mist is under 10 m
    scene.add(wall)
    cam = tp.PerspectiveCamera(50, W / H, 0.1, 2000)
    cam.position.set(0.0, 1.5, 0.0)
    cam.look_at(0.0, 40.0, -300.0)                       # the top rows are sky
    grey = tp.Color(0.8, 0.8, 0.8)

    def shot():
        """(the wall, the sky above it) as mean RGB."""
        r.reset_temporal_history()
        for _ in range(6):
            r.render(scene, cam)
        img = r.read_pixels().astype(np.float64)
        return (img[H // 2 - 10:H // 2 + 10, W // 2 - 20:W // 2 + 20].reshape(-1, 3).mean(0),
                img[2:12, W // 2 - 20:W // 2 + 20].reshape(-1, 3).mean(0))

    def mist():
        r.set_height_fog(density=0.03, base_y=0.0, falloff=1.5, noise_amount=0.0)

    try:
        mist()
        scene.clear_fog()
        wall_mist, sky_mist = shot()
        scene.set_fog_exp2(grey, 0.01)                   # optical depth 3 to the wall
        wall_air, sky_air = shot()
        r.disable_height_fog()
        wall_fog, _ = shot()
        assert np.abs(wall_air - wall_mist).max() > 40.0, "the air under the mist left the far wall clear"
        assert np.abs(wall_air - wall_fog).max() < np.abs(wall_air - wall_mist).max() / 3.0, \
            (wall_mist, wall_air, wall_fog)

        # a sun ahead: the mist's shafts glow, the air's sun glow stays the sky's own
        sun = tp.DirectionalLight(0xffffff, 3.0)
        sun.position.set(0.0, 200.0, -600.0)
        scene.add(sun)
        mist()
        scene.clear_fog()
        _, sky_mist_sun = shot()
        scene.set_fog_exp2(grey, 0.01)
        _, sky_air_sun = shot()
        assert np.abs(sky_air_sun - sky_mist_sun).max() < 25.0, \
            f"the air veiled the sky: {sky_mist_sun} -> {sky_air_sun}"
    finally:
        scene.clear_fog()
        r.disable_height_fog()


@pytest.mark.skipif(not hasattr(tp, "Windscreen"), reason="built without Windscreen")
def test_every_window_of_a_bridge_is_drawn(vk_renderer):
    """A ship's bridge has more windows than a car: the last tints what is behind it as the first does."""
    scene = tp.Scene()
    scene.background = 0x909090
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    cam.position.set(0, 0, 3)
    places = [(-1.4 + 0.7 * (k % 5), 0.9 - 0.9 * (k // 5)) for k in range(15)]
    panes = []
    for x, y in places:
        shape = tp.Windscreen.Shape()
        shape.width = shape.top_width = shape.height = 0.4
        pane = tp.Windscreen(shape)
        pane.wipers = []
        pane.tint = tp.Color(0.3, 0.3, 0.3)
        pane.position.set(x, y, 0)
        scene.add(pane)
        panes.append(pane)

    def middles():
        for _ in range(4):
            vk_renderer.render(scene, cam)
        img = np.asarray(vk_renderer.read_pixels())[..., :3].astype(float).mean(axis=2)
        scale = H / (2 * 3 * math.tan(math.radians(55) / 2))
        at = [(int(H / 2 - y * scale), int(W / 2 + x * scale)) for x, y in places]
        return np.array([img[r - 4:r + 5, c - 4:c + 5].mean() for r, c in at])

    behind_glass = middles()
    for pane in panes:
        pane.visible = False
    bare = middles()
    assert np.all(behind_glass < 0.8 * bare), behind_glass / bare



@pytest.mark.skipif(not hasattr(tp, "Windscreen"), reason="built without Windscreen")
def test_drops_near_the_lens_are_out_of_focus(vk_renderer):
    """Under depth of field, drops on a glass a hand's breadth from the lens are soft, however sharp what is behind them is."""
    scene = tp.Scene()
    scene.background = 0x909090
    ground = tp.MeshBasicMaterial()
    ground.color = 0x101010
    half = tp.Mesh(tp.PlaneGeometry(40, 20), ground)  # dark below, light above: every drop shows it upside down
    half.position.set(0, -10, -6)
    scene.add(half)
    cam = tp.PerspectiveCamera(55, W / H, 0.01, 100)
    cam.position.set(0, 0, 0)
    shape = tp.Windscreen.Shape()
    shape.width = shape.top_width = 0.24
    shape.height = 0.18
    glass = tp.Windscreen(shape)
    glass.wipers = []
    glass.tint = tp.Color(1, 1, 1)
    glass.position.set(0, 0, -0.08)
    glass.rain.rate = 60.0
    glass.rain.wind = tp.Vector3(0, 0, 12)
    glass.set_seed(3)
    scene.add(glass)
    for _ in range(48):
        glass.step(1 / 24, tp.Vector3(0, 0, 0))
    assert glass.drop_count > 50

    def edges():
        """How hard the drops' edges are: the steepest steps they add to the picture."""
        out = []
        for shown in (True, False):
            glass.visible = shown
            for _ in range(4):
                vk_renderer.render(scene, cam)
            out.append(np.asarray(vk_renderer.read_pixels())[..., :3].astype(float).mean(axis=2))
        drops = out[0] - out[1]
        return np.percentile(np.abs(np.diff(drops, axis=1)), 99.5)

    before = (vk_renderer.depth_of_field, vk_renderer.focus_distance)
    try:
        vk_renderer.depth_of_field = False
        sharp = edges()
        vk_renderer.set_camera_exposure(aperture=2.8)
        vk_renderer.focus_distance = 6.0
        vk_renderer.depth_of_field = True
        soft = edges()
    finally:
        vk_renderer.depth_of_field, vk_renderer.focus_distance = before
        vk_renderer.set_camera_exposure()
    assert sharp > 5.0
    assert soft < 0.5 * sharp, (soft, sharp)


def test_a_grade_shows_in_the_very_next_frame(vk_canvas, vk_renderer):
    """A colour grade that changes every frame is on the picture it was set for, with frames in flight
    or without, and the identity takes it off again."""
    r = vk_renderer
    scene = tp.Scene()
    grey = tp.MeshBasicMaterial()
    grey.color = 0x808080
    wall = tp.Mesh(tp.PlaneGeometry(40, 40), grey)
    wall.position.z = -5
    scene.add(wall)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    cam.position.set(0, 0, 0)

    def middle():
        return r.read_pixels()[100:140, 140:180, :3].reshape(-1, 3).mean(0)

    for _ in range(4):
        r.render(scene, cam)
    plain = middle()
    assert plain.min() > 60, plain
    try:
        for gains in ((1.0, 0.5, 0.25), (0.25, 1.0, 0.5), (0.5, 0.25, 1.0)):
            for k in range(5):                           # one after another, nothing read back between
                r.set_color_grade(gain=tp.Vector3(0.1 + 0.1 * k, 0.9, 0.9))
                r.render(scene, cam)
            r.set_color_grade(gain=tp.Vector3(*gains))
            r.render(scene, cam)
            assert np.abs(middle() / plain - gains).max() < 0.04, (gains, middle() / plain)
        r.set_color_grade(gain=tp.Vector3(*gains))       # the same again: still on
        r.render(scene, cam)
        assert np.abs(middle() / plain - gains).max() < 0.04
    finally:
        r.set_color_grade()
    r.render(scene, cam)
    assert np.abs(middle() - plain).max() < 2.0, (middle(), plain)


def test_going_back_to_an_environment_brings_back_its_light(vk_renderer):
    """The environment before the last is kept, filtered: going back to it shows what it showed. One whose
    picture was edited meanwhile is filtered again."""
    r = vk_renderer

    def sky(*rgb):
        return np.broadcast_to(np.array(rgb, np.float32), (32, 64, 3)).copy()

    red, blue = tp.float_texture(sky(0.6, 0.1, 0.1)), tp.float_texture(sky(0.1, 0.1, 0.6))
    scene = tp.Scene()
    white = tp.MeshStandardMaterial()
    white.color = 0xffffff
    white.roughness = 1.0
    scene.add(tp.Mesh(tp.SphereGeometry(1.0, 32, 16), white))
    scene.background = 0x000000
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    cam.position.set(0, 0, 3)
    cam.look_at(0, 0, 0)

    def ball(env):
        scene.environment = env
        for _ in range(12):
            r.render(scene, cam)
        return r.read_pixels()[100:140, 140:180, :3].reshape(-1, 3).mean(0)

    def filtered():
        return r.tlas_stats["environments_filtered"]

    first, other = ball(red), ball(blue)
    assert first[0] > 2 * first[2] and other[2] > 2 * other[0], (first, other)
    before = filtered()
    for _ in range(2):                                   # there and back, twice: each kept in its turn
        assert np.abs(ball(red) - first).max() < 3.0
        assert np.abs(ball(blue) - other).max() < 3.0
    assert filtered() == before
    red.update_float(sky(0.1, 0.6, 0.1))                 # two skies, the one not shown rewritten each time
    green = ball(red)
    assert green[1] > 2 * green[0], (green, first)
    blue.update_float(sky(0.6, 0.1, 0.1))
    assert np.abs(ball(blue) - first).max() < 3.0
    assert filtered() == before + 2


def test_a_sky_lends_an_environment_no_sun(vk_renderer):
    """A dull environment without a sun, a clear Sky in its place for a while, and the environment again: it lights
    the ball as before, with no sun of the Sky's in it."""
    r = vk_renderer
    dull = tp.float_texture(np.full((32, 64, 3), 0.02, np.float32))
    scene = tp.Scene()
    white = tp.MeshStandardMaterial()
    white.color = 0xffffff
    white.roughness = 1.0
    scene.add(tp.Mesh(tp.SphereGeometry(1.0, 48, 24), white))
    dome = tp.Sky()
    dome.scale.set(1000, 1000, 1000)
    dome.sun_position = tp.Vector3(1.0, 0.6, 0.4)
    scene.add(dome)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 5000)
    cam.position.set(0, 0, 3)
    cam.look_at(0, 0, 0)

    def ball(env):
        """The side of it the Sky's sun is on."""
        scene.environment = env
        for _ in range(12):
            r.render(scene, cam)
        return r.read_pixels()[90:150, 170:200, :3].astype(float).mean()

    before = ball(dull)
    assert before > 10 and not r.env_sun_found
    ball(None)
    assert r.env_sun_found
    after = ball(dull)
    assert not r.env_sun_found
    assert abs(after - before) < 3.0, (before, after)


@pytest.mark.skipif(not hasattr(tp, "Windscreen"), reason="built without Windscreen")
def test_a_film_of_water_is_clear_from_either_side(vk_renderer):
    """A splash before a bright wall: water, from the seat and from outside the car, not a dark smear."""
    r = vk_renderer
    scene = tp.Scene()
    scene.background = 0x000000
    wall = tp.MeshBasicMaterial()
    wall.color = 0xb0b0b0
    wall.side = tp.Side.Double
    for z in (-6, 6):
        sheet = tp.Mesh(tp.PlaneGeometry(120, 120), wall)
        sheet.position.z = z
        scene.add(sheet)
    shape = tp.Windscreen.Shape()
    shape.width = shape.top_width = 1.6
    shape.height = 1.2
    pane = tp.Windscreen(shape)
    pane.wipers = []
    pane.tint = tp.Color(1, 1, 1)
    pane.rain.rate = 0.0
    pane.rain.drip = 0.0
    pane.set_seed(2)
    scene.add(pane)
    cam = tp.PerspectiveCamera(45, W / H, 0.05, 100)
    seats = {"from the seat": (0, 0, 1.2), "from outside": (0, 0, -1.2), "from outside, aslant": (1.4, 0, -0.3)}

    def middle(seat):
        cam.position.set(*seats[seat])
        cam.look_at(0, 0, 0)
        r.camera_cut()
        for _ in range(6):
            r.render(scene, cam)
        return r.read_pixels()[90:150, 148:172, :3].astype(float).mean()

    dry = {seat: middle(seat) for seat in seats}
    pane.splash(tp.Vector2(0, 0), tp.Vector2(0.4, 0.3), tp.Vector2(0, 0), 1.5, 0.05)
    for _ in range(18):                                  # until most of the air has left it
        pane.step(1 / 60, tp.Vector3(0, 0, 0))
    depth = np.mean([pane.film_depth(x, y) for x in np.linspace(-0.15, 0.15, 7) for y in np.linspace(-0.12, 0.12, 7)])
    assert depth > 1e-4
    wet = {seat: middle(seat) for seat in seats}
    for seat in seats:
        assert wet[seat] > 0.9 * dry[seat], (seat, wet, dry)


@pytest.mark.skipif(not hasattr(tp, "Windscreen"), reason="built without Windscreen")
def test_a_windscreen_comes_and_goes_without_a_rebuild(vk_renderer):
    """Another seat, another view: a pane that is hidden and shown again is there when it is shown, not there when
    it is not, and neither lists the scene anew. Taken out of the scene, it is gone."""
    r = vk_renderer
    scene, cam = make_scene()
    shape = tp.Windscreen.Shape()
    shape.width = shape.top_width = 2.0
    shape.height = 1.6
    pane = tp.Windscreen(shape)
    pane.wipers = []
    pane.tint = tp.Color(0.3, 0.3, 0.3)
    pane.position.set(*(0.5 * np.array([cam.position.x, cam.position.y, cam.position.z])))
    pane.look_at(cam.position)
    scene.add(pane)

    def middle():
        r.camera_cut()
        for _ in range(4):
            r.render(scene, cam)
        return r.read_pixels()[100:140, 140:180, :3].astype(float).mean()

    behind = middle()
    pane.visible = False
    bare = middle()
    assert behind < 0.6 * bare, (behind, bare)
    counted = ("structural_rebuilds", "slot_edits", "history_resets")
    before = {k: r.tlas_stats[k] for k in counted}
    for _ in range(2):
        pane.visible = True
        assert abs(middle() - behind) < 3.0
        pane.visible = False
        assert abs(middle() - bare) < 3.0
    assert {k: r.tlas_stats[k] for k in before} == before
    pane.visible = True
    assert abs(middle() - behind) < 3.0
    scene.remove(pane)
    assert abs(middle() - bare) < 3.0
    del pane
    gc.collect()  # nothing the renderer keeps refers to it any more
    assert abs(middle() - bare) < 3.0
