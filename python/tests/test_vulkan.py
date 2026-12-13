"""Vulkan deferred renderer + G-buffer AOV readback.

Skips entirely on a GL-only build (threepp.HAS_VULKAN is False). On a Vulkan
build these require a Vulkan-capable GPU.
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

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
    return tp.VulkanRenderer(vk_canvas)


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


def test_frame_timings_name_every_timed_pass(vk_renderer):
    """frame_timings carries a key for every pass gpu_pass_sum_ms adds up. The
    ocean's four stages once had none: 2.8 ms of a harbour frame was in the sum
    and under no name, so a profile of that scene could not say where it went."""
    scene, cam = make_scene()
    for _ in range(4):                                    # the queries of a frame are read a frame later
        vk_renderer.render(scene, cam)
    ft = dict(vk_renderer.frame_timings)
    for key in ("ocean_fft_ms", "ocean_displace_ms", "ocean_foam_ms", "ocean_blas_ms",
                "particle_density_ms", "particle_emit_ms",
                "splat_ms", "splat_project_ms", "splat_sort_ms", "splat_raster_ms"):
        assert key in ft, f"frame_timings has no {key}"
    assert all(isinstance(v, float) and v >= 0.0 for v in ft.values())
    # The three splat stages partition splat_ms, and the totals and CPU times
    # are not passes; what is left is the disjoint set the sum is built from
    # (plus the sensor-image pass, which has no field and is off here).
    not_summed = {"splat_project_ms", "splat_sort_ms", "splat_raster_ms",
                  "gpu_total_ms", "gpu_pass_sum_ms",
                  "cpu_ensure_scene_ms", "cpu_record_ms", "cpu_frame_ms"}
    named = sum(v for k, v in ft.items() if k not in not_summed)
    assert named == pytest.approx(ft["gpu_pass_sum_ms"], abs=1e-3)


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
        return tp.VulkanRenderer(canvas)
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
    """Change the background and restart the temporal history. TAA weights a new
    frame by its duration (the blend is anchored at 90 fps), so without the reset
    the first frame after a full-screen change is mostly the old picture when
    frames come fast: (202, 53, 0) for red to green at 1.4 ms a frame, green
    alone from 50 ms. With the reset that frame is the new picture at any frame
    rate, and a readback of an older swapchain image still reads the old one."""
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


def test_read_scene_pixels_without_scene_capture_raises(vk_renderer):
    """With scene capture off there is no scene copy to read: an error, not an
    (H, W, 3) array of whatever the allocator left there."""
    scene, cam = _flat_scene(0xff0000)
    vk_renderer.scene_capture = False
    vk_renderer.render(scene, cam)
    with pytest.raises(RuntimeError, match="scene_capture"):
        vk_renderer.read_scene_pixels()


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


def test_deferred_read_pixels_gives_the_same_frames_one_call_late():
    """read_pixels(deferred=True) returns the frame the call before queued, without waiting for
    the one just rendered. The frames are the ones read_pixels() gives, bit for bit: a new
    renderer each time, a box that turns and the clock set, so every frame is its own."""
    def frames(read):
        canvas = tp.Canvas("vk-deferred", width=W, height=H, headless=True, vsync=False)
        r = tp.VulkanRenderer(canvas, flush_frames=1)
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


def test_a_deferred_frame_outlives_a_resize():
    """The frame queued before a resize comes back whole, at the size it was drawn at."""
    canvas = tp.Canvas("vk-deferred-resize", width=W, height=H, headless=True, vsync=False)
    r = tp.VulkanRenderer(canvas, flush_frames=1)
    scene, cam = make_scene()
    r.render(scene, cam)
    direct = r.read_pixels()
    assert r.read_pixels(deferred=True) is None
    r.set_size(W + 80, H + 40)
    for _ in range(2):                          # the resize is made at the end of the first
        r.render(scene, cam)
    assert np.array_equal(r.read_pixels(deferred=True), direct)
    assert np.array_equal(r.flush_pixels(), r.read_pixels())


def test_hud_pass_after_a_readback_is_dropped_with_a_hint(vk_canvas, vk_renderer, capfd):
    """A HUD pass draws onto the frame the scene render opened. After a readback
    that frame is finished, and the pass would open one of its own: the HUD over
    a cleared image, presented right after the scene. It is dropped instead, and
    the renderer says to move it before the readback. The hint prints once per
    process."""
    scene, cam = _flat_scene(0x00ff00)
    hud, hud_cam = _hud_patch()
    got = {}

    def readback_then_hud():
        vk_renderer.render(scene, cam)
        got["scene"] = vk_renderer.read_pixels()
        vk_renderer.render(hud, hud_cam)

    capfd.readouterr()
    assert vk_canvas.animate_once(readback_then_hud)
    err = capfd.readouterr().err
    assert "before the readback" in err, "no hint was printed; stderr was:\n" + err
    assert _centre(got["scene"]) == "g"
    # The frame that was presented is the scene, not the HUD over a cleared image.
    assert _centre(vk_renderer.read_pixels()) == "g"
    # The next frame is whole again: the drop does not outlive its frame.
    assert vk_canvas.animate_once(
        lambda: (vk_renderer.render(scene, cam), vk_renderer.render(hud, hud_cam)))
    assert _centre(vk_renderer.read_pixels()) == "b"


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


def test_a_views_pixels_inside_the_frame_are_that_frames(vk_canvas, vk_renderer):
    """A secondary view is rendered in the same submission as the primary, so its
    pixels are the frame before too until the frame is finished."""
    scene, cam = make_scene()
    vk_renderer.render(scene, cam)                         # a view needs a first frame
    side = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    side.position.set(0.0, 0.0, 4.0)
    side.look_at(0, 0, 0)
    view = vk_renderer.add_view(side, W, H)
    assert view
    try:
        for _ in range(3):
            vk_renderer.render(scene, cam)
        old = vk_renderer.read_view_rgb_pixels(view)
        side.position.set(-3.0, 2.0, 1.0)
        side.look_at(0, 0, 0)
        got = {}

        def render_then_read():
            vk_renderer.render(scene, cam)
            got["view"] = vk_renderer.read_view_rgb_pixels(view)

        assert vk_canvas.animate_once(render_then_read)
        want = vk_renderer.read_view_rgb_pixels(view)
    finally:
        vk_renderer.remove_view(view)
        vk_renderer.render(scene, cam)                     # the removal lands between frames
    assert not np.array_equal(want, old)
    np.testing.assert_array_equal(got["view"], want)


@pytest.mark.parametrize("read", [lambda r: r.read_pixels(), lambda r: r.read_gbuffer_aov_raw("depth")],
                         ids=["pixels", "depth"])
def test_hud_pass_after_a_readback_belongs_to_the_next_scene_render(vk_canvas, vk_renderer, read):
    """A read inside the frame finishes it, so a HUD pass right after it has
    nothing to draw on and is dropped. A scene render after the read opens a new
    frame, and a HUD pass after that one is drawn."""
    scene, cam = _flat_scene(0x00ff00)
    hud, hud_cam = _hud_patch()
    vk_renderer.reset_temporal_history()

    def hud_right_after_the_read():
        vk_renderer.render(scene, cam)
        read(vk_renderer)
        vk_renderer.render(hud, hud_cam)

    assert vk_canvas.animate_once(hud_right_after_the_read)
    assert _centre(vk_renderer.read_pixels()) == "g"

    def scene_again_then_hud():
        vk_renderer.render(scene, cam)
        read(vk_renderer)
        vk_renderer.render(scene, cam)
        vk_renderer.render(hud, hud_cam)

    assert vk_canvas.animate_once(scene_again_then_hud)
    assert _centre(vk_renderer.read_pixels()) == "b"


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


def test_material_texture_mips_cover_an_odd_sized_image(vk_renderer):
    """A material texture whose size is not a power of two is box-filtered all
    the way down its mip chain. 437 x 301 drawn 4x minified samples level 2
    (109 x 75): its last column is a quarter of the texture's last column, and
    one-texel stripes are an even grey. The BC7 chain used to pair texels up
    and leave the odd one out at every odd level, so a 1 px frame was gone two
    levels down and a tiling texture no longer met itself. The uncompressed
    chain (THREEPP_NO_BC, or no BC7 on the device) was blitted bilinearly: two
    taps over 2 + 1/218 texels, a box at the image's edges and a point sample
    at its middle, where the stripes came out solid."""
    tw, th, qw, qh, x0, y0 = 437, 301, 109, 75, 100, 80
    px = np.full((th, tw, 4), 255, np.uint8)
    px[th // 3:2 * th // 3, 0::2, :3] = 0                 # a band of 1 px stripes
    px[:, -1, :2] = 0                                     # the last column, blue
    px[-1, :, :2] = 0                                     # the last row (v = 1, the top on screen)
    tex = tp.data_texture(px, True)
    tex.wrap_s = tex.wrap_t = tp.TextureWrapping.ClampToEdge
    mat = tp.MeshBasicMaterial()
    mat.map = tex
    quad = tp.Mesh(tp.PlaneGeometry(qw, qh), mat)         # one world unit is one pixel
    quad.position.set(x0 + qw / 2, H - (y0 + qh / 2), 0)
    scene = tp.Scene()
    scene.background = 0x000000
    scene.add(quad)
    fov = 30.0
    cam = tp.PerspectiveCamera(fov, W / H, 10.0, 5000.0)
    cam.position.set(W / 2, H / 2, (H / 2) / math.tan(math.radians(fov / 2)))
    cam.look_at(W / 2, H / 2, 0)

    albedo = vk_renderer.render_aov(scene, cam, "albedo").astype(int)   # linear
    assert albedo[y0 + qh // 6, x0 + qw // 2].min() > 250, "the quad is not where the test looks"
    # Black and white in equal parts are 0.5 in linear light, wherever they lie.
    stripes = albedo[y0 + qh // 3 + 3:y0 + 2 * qh // 3 - 3, x0 + 5:x0 + qw - 5]
    assert np.abs(stripes - 127.5).max() < 30, "1 px stripes are not an even grey two levels down"
    # A quarter blue in white is (191, 191, 255); the raster's sub-pixel jitter
    # can blend that halfway into the white texel beside it, and move the
    # quad's edge by one pixel. White (the old chain) and the background are
    # neither.
    framed = (albedo[..., 2] > 240) & (albedo[..., 0] < 235) & (albedo[..., 1] < 235)
    right = framed[y0 + 10:y0 + qh // 3 - 3, x0 + qw - 2:x0 + qw]   # above the stripes
    top = framed[y0:y0 + 2, x0 + 10:x0 + qw - 10]
    assert right.any(axis=1).all(), "the texture's last column is missing from its mips"
    assert top.any(axis=0).all(), "the texture's last row is missing from its mips"


def test_sim_time_round_trips(vk_renderer):
    """The deterministic frame clock: None on the wall clock (the default), a
    pinned value reads back exactly, and None or a negative value releases it."""
    try:
        assert vk_renderer.sim_time is None
        vk_renderer.sim_time = 4.25
        assert vk_renderer.sim_time == pytest.approx(4.25)
        vk_renderer.sim_time = -1.0
        assert vk_renderer.sim_time is None
        vk_renderer.sim_time = 4.25
        vk_renderer.sim_time = None
        assert vk_renderer.sim_time is None
    finally:
        vk_renderer.sim_time = None  # back to the wall clock


def test_resident_mesh_first_show_is_no_structural_rebuild(vk_renderer):
    """Object3D.resident: a mesh hidden before it was ever rendered gets its
    entries at once, so its first show is no structural rebuild; since the
    stable entry slots a hidden mesh beside it without the hint pays none
    either: its entries are written into free slots (VulkanVisibilityToggle_test
    covers the pixels and the ray masks)."""
    scene, cam = make_scene()
    lens = tp.Mesh(tp.SphereGeometry(0.2), tp.MeshStandardMaterial())
    lens.position.set(-0.6, 0.9, 0.0)
    lens.visible = False
    lens.resident = True
    plain = tp.Mesh(tp.SphereGeometry(0.2), tp.MeshStandardMaterial())
    plain.position.set(0.6, 0.9, 0.0)
    plain.visible = False
    scene.add(lens, plain)

    def structural_after(frames=3):
        for _ in range(frames):
            vk_renderer.render(scene, cam)
        return vk_renderer.tlas_stats["structural_rebuilds"]

    s0 = structural_after()
    lens.visible = True
    assert structural_after() == s0, "a resident mesh's first show rebuilt the scene"
    lens.visible = False
    assert structural_after() == s0
    plain.visible = True
    # Stable entry slots: a mesh without the hint is shown by a slot edit too.
    assert structural_after() == s0, "a mesh without the hint: its first show rebuilt the scene"
    stats = vk_renderer.tlas_stats
    assert set(stats) >= {"structural_rebuilds", "slot_edits", "history_resets"}
    assert stats["slot_edits"] >= 1, "the first shows were slot edits"
    assert stats["history_resets"] >= 1, "the first build wiped the histories once"


_OCEAN_PROBES = [(0.0, 0.0), (13.5, -7.25), (-41.0, 30.5)]


def _ocean_heights(renderer, *, t0, frames=4, dt=1.0 / 30.0, pace_s=0.0):
    """Render a fresh Ocean for `frames` frames with renderer.sim_time stepped
    from t0 by dt, sleeping pace_s of WALL time between frames, and return the
    CPU-mirrored wave height at a few probes."""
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
    wall time between frames. Runs one renderer frame per render() with presents
    suppressed (the film/bench mode), where the frames in flight really overlap;
    with the binding's default 3 flush frames per render(), or a presenting hidden
    window, the pipeline drains every call and the race cannot show. Before the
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
        renderer = tp.VulkanRenderer(canvas, flush_frames=1)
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


def test_admitted_says_when_a_hidden_mesh_can_be_shown_for_free(vk_renderer):
    """renderer.admitted(mesh): whether a mesh's admission has landed, so that a
    streamed world can show a prefetched cell once it costs nothing to show. A
    mesh added hidden with resident = True is admitted over the frames after it
    was added (its BLAS, its map's encode and upload); shown before that, its
    show pays the admission on the frame of the show. Until 2026-10-20 only the
    global admission counters said anything."""
    scene, cam = make_scene()
    plain = tp.Mesh(tp.BoxGeometry(0.3, 0.3, 0.3), tp.MeshStandardMaterial())
    plain.position.set(-1.0, 0.5, 0.0)
    scene.add(plain)
    mat = tp.MeshStandardMaterial()
    mat.map = tp.data_texture(np.random.default_rng(3).integers(0, 255, (512, 512, 4), dtype=np.uint8), True)
    ahead = tp.Mesh(tp.SphereGeometry(0.3, 61, 31), mat)
    ahead.position.set(0.8, 0.0, 0.0)
    ahead.visible = False
    ahead.resident = True
    never = tp.Mesh(tp.BoxGeometry(0.2, 0.2, 0.2), tp.MeshStandardMaterial())
    assert not vk_renderer.admitted(never), "a mesh the renderer never saw"
    vk_renderer.render(scene, cam)                        # a new scene: its first render rebuilds (admits all)
    assert vk_renderer.admitted(plain), "a shown mesh is admitted by its first render"
    scene.add(ahead)                                      # into a live scene: a slot edit places it
    vk_renderer.render(scene, cam)
    sync = os.environ.get("THREEPP_VULKAN_SYNC_ADMIT") == "1"
    assert vk_renderer.admitted(ahead) == sync, "the hidden mesh's admission landed on its add frame"
    s0 = vk_renderer.tlas_stats
    frames = 0
    while not vk_renderer.admitted(ahead) and frames < 120:
        vk_renderer.render(scene, cam)
        frames += 1
    assert vk_renderer.admitted(ahead), "the hidden mesh was never admitted"
    print(f"\nthe hidden mesh admitted {frames} frames after its add frame")
    ahead.visible = True
    vk_renderer.render(scene, cam)
    s1 = vk_renderer.tlas_stats
    assert s1["structural_rebuilds"] == s0["structural_rebuilds"]
    assert vk_renderer.admitted(ahead)
    scene.remove(ahead)
    vk_renderer.render(scene, cam)
    assert not vk_renderer.admitted(ahead), "a removed mesh holds no entries"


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
    # of the swapped tones 24 frames on. This test is about the upload.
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


def test_domain_randomisation_swaps_are_slot_edits(vk_renderer):
    """Domain randomisation: every reset gives 50 meshes a new material or a new
    map (a texture of its own each time). Until 2026-10-20 every reset was a
    structural rebuild (the entry list re-derived behind a device drain); now
    each is a slot edit that places the swapped meshes again, and the textures
    the previous reset used are freed as it goes (texture slots do not run out
    over a long randomisation run). The reset cost is printed."""
    scene, cam = make_scene()
    rng = np.random.default_rng(7)
    meshes = []
    for i in range(50):
        m = tp.Mesh(tp.BoxGeometry(0.14, 0.14, 0.14), tp.MeshStandardMaterial())
        m.position.set(-1.3 + (i % 10) * 0.29, -0.7 + (i // 10) * 0.3, 0.6)
        scene.add(m)
        meshes.append(m)

    def new_material():
        mat = tp.MeshStandardMaterial()
        mat.color = tp.Color(*rng.random(3))
        mat.roughness = float(rng.random())
        mat.map = tp.data_texture(rng.integers(0, 255, (32, 32, 4), dtype=np.uint8), True)
        return mat

    for m in meshes:
        m.set_material(new_material())
    for _ in range(3):
        vk_renderer.render(scene, cam)
    s0 = vk_renderer.tlas_stats
    costs = []
    for reset in range(100):
        for m in meshes:
            if reset % 2 == 0:
                m.set_material(new_material())          # a material swap
            else:
                m.material.map = tp.data_texture(rng.integers(0, 255, (32, 32, 4), dtype=np.uint8), True)
                m.material.needs_update()               # a texture swap
        t0 = time.perf_counter()
        vk_renderer.render(scene, cam)
        costs.append((time.perf_counter() - t0) * 1e3)
    s1 = vk_renderer.tlas_stats
    costs.sort()
    print(f"\n100 resets of 50 meshes: render() median {costs[50]:.2f} ms, max {costs[-1]:.2f} ms; "
          f"{s1['swap_edits'] - s0['swap_edits']} swaps as slot edits, "
          f"{s1['structural_rebuilds'] - s0['structural_rebuilds']} structural rebuilds, "
          f"{s1['textures_pruned'] - s0['textures_pruned']} textures freed")
    assert s1["structural_rebuilds"] == s0["structural_rebuilds"], "a reset rebuilt the scene"
    assert s1["swap_edits"] - s0["swap_edits"] >= 100 * 50
    assert s1["textures_pruned"] - s0["textures_pruned"] >= 98 * 50, "the replaced textures were not freed"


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


def test_unknown_aov_raises(vk_renderer):
    scene, cam = make_scene()
    with pytest.raises(ValueError):
        vk_renderer.render_aov(scene, cam, "not_an_aov")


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

    for _ in range(3):  # flush MAILBOX
        canvas.animate_once(lambda: (renderer.render(scene, cam), ui.render(draw)))
    img = renderer.read_pixels()
    panel = img[8:128, 8:188]
    assert int(panel.max()) - int(panel.min()) > 40, "Vulkan UI panel did not draw"


@pytest.mark.skipif(not tp.HAS_IMGUI, reason="built without imgui")
def test_imgui_vulkan_canvas_needs_renderer():
    canvas = tp.Canvas("imgui-vk2", width=64, height=64, headless=True, vsync=False)
    tp.VulkanRenderer(canvas)
    # A renderer is required on every backend; omitting it must fail (pybind
    # raises TypeError for the missing arg, our own guard raises ValueError).
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        tp.ImguiContext(canvas)


def test_depth_occlusion(vk_renderer):
    # A box in front of the wall must read nearer at the centre than the wall.
    scene = tp.Scene()
    scene.add(tp.AmbientLight(0xffffff, 1.0))
    scene.add(tp.Mesh(tp.PlaneGeometry(60, 60), tp.MeshStandardMaterial()))  # z=0
    box = tp.Mesh(tp.BoxGeometry(2, 2, 2), tp.MeshStandardMaterial())
    box.position.set(0, 0, 3)  # front face at z=4
    scene.add(box)
    cam = tp.PerspectiveCamera(50, W / H, 0.1, 100)
    cam.position.set(0, 0, 8)  # 8 from wall, 4 from box front
    cam.look_at(0, 0, 0)
    depth = vk_renderer.read_depth(scene, cam)
    assert depth[H // 2, W // 2] == pytest.approx(4.0, abs=0.1)   # box front
    assert depth[5, 5] == pytest.approx(8.0, abs=0.1)             # wall behind


def test_depth_orthographic_is_planar_too(vk_renderer):
    # An orthographic camera's reverse-Z depth is LINEAR in the distance, not
    # hyperbolic as a perspective camera's: decoded with the perspective
    # formula a wall 100 m away read 0.111 m. The wall fills the frame, so the
    # corners read the same distance as the centre.
    scene = tp.Scene()
    scene.add(tp.AmbientLight(0xffffff, 1.0))
    scene.add(tp.Mesh(tp.PlaneGeometry(60, 60), tp.MeshStandardMaterial()))
    half = 5.0
    cam = tp.OrthographicCamera(-half, half, half * H / W, -half * H / W, 0.1, 1000)
    cy, cx = H // 2, W // 2
    for dist in (3.0, 50.0, 100.0):
        cam.position.set(0, 0, dist)
        cam.look_at(0, 0, 0)
        depth = vk_renderer.read_depth(scene, cam)
        assert depth[cy, cx] == pytest.approx(dist, rel=1e-3)
        assert depth[2, 2] == pytest.approx(dist, rel=1e-3)


def test_orthographic_scene_rendering_defaults_on(vk_renderer):
    assert vk_renderer.orthographic_scene_rendering is True
    try:
        vk_renderer.orthographic_scene_rendering = False
        assert vk_renderer.orthographic_scene_rendering is False
    finally:
        vk_renderer.orthographic_scene_rendering = True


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


@pytest.mark.parametrize("projection", ["perspective", "orthographic"])
def test_top_down_view_keeps_the_nearest_surface(vk_renderer, projection):
    # A red box on a blue ground plane with a green patch on its lid, seen from
    # straight above. Under an OrthographicCamera the Vulkan backend used to
    # draw this as a 2D overlay (painter's order, no depth, black clear), so
    # the ground, added last, covered the box and the background never showed.
    # Both projections frame the ground plane at 1 m half-height, so the same
    # pixel samples land on the same surfaces.
    scene = tp.Scene()
    scene.background = 0x808080
    scene.add(tp.HemisphereLight(0xffffff, 0xffffff, 1.0))

    def mat(c):
        m = tp.MeshStandardMaterial()
        m.color = c
        m.roughness = 1.0
        return m

    box = tp.Mesh(tp.BoxGeometry(0.6, 0.6, 0.6), mat(0xff0000))
    box.position.y = 0.3
    scene.add(box)
    lid = tp.Mesh(tp.PlaneGeometry(0.2, 0.2), mat(0x00ff00))
    lid.rotation.x = -math.pi / 2
    lid.position.y = 0.601
    scene.add(lid)
    ground = tp.Mesh(tp.PlaneGeometry(1.6, 1.6), mat(0x0000ff))
    ground.rotation.x = -math.pi / 2
    scene.add(ground)

    if projection == "orthographic":
        cam = tp.OrthographicCamera(-W / H, W / H, 1, -1, 0.1, 100)
    else:  # tan(fov/2) = 1 m / 10 m puts the ground's half-height at 1 m too
        cam = tp.PerspectiveCamera(2 * math.degrees(math.atan(0.1)), W / H, 0.1, 100)
    cam.position.set(0, 10, 0)
    cam.up.set(0, 0, -1)
    cam.look_at(0, 0, 0)

    img = vk_renderer.render_aov(scene, cam, "rgb")
    px_per_m = H / 2
    cy, cx = H // 2, W // 2

    def at(metres):
        return img[cy, cx + int(metres * px_per_m)]

    assert _dominant(at(0.0)) == "g", f"lid patch: {at(0.0)}"
    assert _dominant(at(0.2)) == "r", f"box lid: {at(0.2)}"
    assert _dominant(at(0.55)) == "b", f"ground: {at(0.55)}"
    assert _dominant(at(-1.25)) == "grey", f"background: {at(-1.25)}"


def test_ortho_overlay_warns_about_a_lit_scene(vk_renderer, capfd):
    # With the flag off, a standalone ortho render is the 2D overlay, which
    # draws every mesh as a flat fill. MeshBasicMaterial art is what that path
    # is for and stays quiet; a lit material means the camera was a 3D view,
    # and the renderer says which flag to set. The hint prints once per process.
    cam = tp.OrthographicCamera(-W / H, W / H, 1, -1, 0.1, 100)
    cam.position.set(0, 0, 10)
    cam.look_at(0, 0, 0)
    flat = tp.Scene()
    flat.add(tp.Mesh(tp.PlaneGeometry(1, 1), tp.MeshBasicMaterial()))
    lit = tp.Scene()
    lit.add(tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial()))
    try:
        vk_renderer.orthographic_scene_rendering = False
        capfd.readouterr()
        vk_renderer.render(flat, cam)
        err = capfd.readouterr().err
        assert "setOrthographicSceneRendering" not in err, err
        vk_renderer.render(lit, cam)
        err = capfd.readouterr().err
        assert "setOrthographicSceneRendering(true)" in err, \
            "no hint was printed; stderr was:\n" + err
    finally:
        vk_renderer.orthographic_scene_rendering = True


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


def test_ocean_is_displaced_mesh_with_knobs():
    ocean = tp.Ocean(size=500.0)
    assert isinstance(ocean, tp.DisplacedMesh)
    assert isinstance(ocean, tp.Mesh)
    # inherited Object3D API works across threepp's virtual base
    ocean.position.set(1, 2, 3)
    assert ocean.position.x == 1
    # params + warp are mutable sub-objects
    assert ocean.params.tile_size_0 == pytest.approx(500.0)
    ocean.params.wind_speed = 6.5
    assert ocean.params.wind_speed == pytest.approx(6.5)
    ocean.warp_toward(10.0, -4.0, 0.2)
    assert ocean.warp.half_range > 0 and ocean.warp.center_x == pytest.approx(10.0)
    # a vessel's footprint: the hull exclusion, on its own waterline plane
    ocean.hull_exclusion.set_pose(4.0, -3.0, 0.7, yaw=0.5, pitch=0.04, roll=-0.2,
                                  half_length=4.8, half_beam=1.5)
    h = ocean.hull_exclusion
    assert (h.center_x, h.center_z, h.center_y) == pytest.approx((4.0, -3.0, 0.7))
    assert (h.pitch, h.roll, h.half_length) == pytest.approx((0.04, -0.2, 4.8))
    assert h.sin_yaw == pytest.approx(math.sin(0.5))


def test_ocean_carries_several_vessels():
    ocean = tp.Ocean(size=500.0)
    assert tp.DisplacedMesh.MAX_VESSELS == 8
    with pytest.raises(IndexError):
        ocean.vessel(tp.DisplacedMesh.MAX_VESSELS)
    # vessel 0 IS the mesh-level hull_exclusion (the single-vessel API)
    boat = ocean.vessel(0)
    boat.hull_exclusion.set_pose(0.0, 0.0, half_length=3.0, half_beam=1.0)
    assert ocean.hull_exclusion.half_length == pytest.approx(3.0)
    assert boat.index == 0
    # a second vessel: its own footprint, the boat's untouched
    ship = ocean.vessel(1)
    assert ship.hull_exclusion.half_length == 0.0 and "off" in repr(ship)
    ship.hull_exclusion.set_pose(200.0, 0.0, yaw=0.0, half_length=30.0, half_beam=6.0)
    assert ocean.hull_exclusion.half_length == pytest.approx(3.0)
    assert "off" not in repr(ship)
    ship.hull_exclusion.half_length = 0.0     # half_length 0 takes a vessel off the ocean
    assert "off" in repr(ship)
    # a handle keeps its ocean alive
    del ocean, boat
    assert ship.hull_exclusion.half_beam == pytest.approx(6.0)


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


def test_point_light_lights_the_ocean(vk_renderer):
    """A PointLight over the sea is the water's light too. The water shade
    looped the directional and spot lights only, so a lantern lit the hull
    beside it and left the water under it black. Night scene, no environment:
    the lamp is the only thing that can put light on the water."""
    scene = tp.Scene()
    scene.background = 0x000000
    # No choppiness, so no folded crests and no foam: foam is shaded as an
    # opaque surface and took the lamp all along, which is not the water.
    scene.add(tp.Ocean(size=200.0, resolution=128, fft_size=256, wind_speed=6.0, choppiness=0.0))
    lamp = tp.PointLight(0xffffff, 300.0, 0.0, 2.0)
    lamp.position.set(0, 4, 0)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 400)
    cam.position.set(0, 9, -24)
    cam.look_at(0, 0, 0)                                  # the water under the lamp = frame centre

    def water_under_lamp():
        vk_renderer.reset_temporal_history()
        for _ in range(4):
            vk_renderer.sim_time = 5.0                    # the same sea both times
            vk_renderer.render(scene, cam)
        img = vk_renderer.read_pixels()
        return float(img[H // 2 - 12:H // 2 + 12, W // 2 - 16:W // 2 + 16].mean())

    try:
        dark = water_under_lamp()
        scene.add(lamp)
        lit = water_under_lamp()
    finally:
        vk_renderer.sim_time = None
    assert dark < 2.0, "the unlit night sea is not black"
    assert lit > dark + 20.0, "the point light left the water under it dark"


def test_ocean_wake_field_knobs_patches_and_sources():
    ocean = tp.Ocean(size=500.0)
    wf = ocean.wake_field
    assert wf.resolution == 0                             # off until asked for
    assert tp.DisplacedMesh.MAX_WAKE_PATCHES == 8 and tp.DisplacedMesh.MAX_WAKE_SOURCES >= 64
    wf.resolution, wf.patches = 256, 2
    wf.foam_life = 3.0
    assert (ocean.wake_field.resolution, ocean.wake_field.patches) == (256, 2)
    assert ocean.wake_field.foam_life == pytest.approx(3.0)
    patch = ocean.wake_patch(1)
    assert patch.size == 0.0 and "off" in repr(patch)
    patch.set(4.0, -2.0, 32.0)
    patch.eddy = 0.8
    again = ocean.wake_patch(1)                           # a reference into the mesh, not a copy
    assert (again.center_x, again.center_z, again.size, again.eddy) == pytest.approx((4.0, -2.0, 32.0, 0.8))
    with pytest.raises(IndexError):
        ocean.wake_patch(tp.DisplacedMesh.MAX_WAKE_PATCHES)
    ocean.add_wake_source(1.0, 2.0, vx=-0.5, radius=0.3, foam=1.0, x_prev=0.0, z_prev=2.0)
    ocean.add_wake_source(1.0, 2.0)                       # a point, nothing in it
    # the ripples: off until asked for, a window of their own for a patch, a source's push
    assert wf.ripple_resolution == 0
    wf.ripple_resolution, wf.ripple_life, wf.ripple_gain = 256, 9.0, 0.8
    assert (ocean.wake_field.ripple_resolution, ocean.wake_field.ripple_life) == (256, pytest.approx(9.0))
    assert again.ripple_size == 0.0                       # the patch's own window
    patch.set_ripples(5.0, -1.0, 16.0)
    assert (again.ripple_center_x, again.ripple_center_z, again.ripple_size) == pytest.approx((5.0, -1.0, 16.0))
    ocean.add_wake_source(1.0, 2.0, radius=0.2, push=500.0, ax=0.6, az=0.8, patch=1)
    ocean.clear_wake_sources()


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


def test_wake_field_marks_the_water_where_it_was_made(vk_renderer):
    """A source of foam whitens the water under it and not the water beside it,
    the mark stays in the world when its patch moves on, a frame at the same
    instant changes nothing, and turning the patch off takes the mark away."""
    scene = tp.Scene()
    scene.background = 0x000000
    scene.add(tp.HemisphereLight(0xffffff, 0x404040, 1.0))
    ocean = tp.Ocean(size=200.0, resolution=128, fft_size=256, wind_speed=3.0, choppiness=0.0)
    ocean.params.foam_amount = 0.0
    ocean.wake_field.resolution, ocean.wake_field.patches = 256, 1
    patch = ocean.wake_patch(0)
    patch.set(0.0, 0.0, 32.0)
    scene.add(ocean)
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 400)
    cam.position.set(0, 20, 0.01)
    cam.look_at(0, 0, 0)                                  # straight down: world (0, 0) is the frame's centre

    def look(t):
        vk_renderer.reset_temporal_history()
        for _ in range(4):
            vk_renderer.sim_time = t                      # four frames at one instant: the field steps once
            vk_renderer.render(scene, cam)
        img = vk_renderer.read_pixels().astype(float)
        mid = img[H // 2 - 6:H // 2 + 6, W // 2 - 6:W // 2 + 6].mean()
        side = img[H // 2 - 6:H // 2 + 6, W // 8 - 6:W // 8 + 6].mean()
        return mid, side

    try:
        mid0, side0 = look(5.0)
        ocean.add_wake_source(0.0, 0.0, radius=1.2, foam=1.0)
        for k in range(1, 11):                            # a second of it: air goes down in gulps, no one instant fills the mark
            vk_renderer.sim_time = 5.0 + 0.1 * k
            vk_renderer.render(scene, cam)
        mid1, side1 = look(6.0)
        assert mid1 > mid0 + 40.0, "the source left no foam under it"
        assert abs(side1 - side0) < 6.0, "the mark reached water it was not put on"
        ocean.clear_wake_sources()
        patch.set(3.0, 0.0, 32.0)                         # the patch moves on; the mark is the world's
        mid2, _ = look(6.1)
        assert mid2 > mid0 + 30.0, "the mark went with its patch"
        patch.size = 0.0
        mid3, _ = look(6.2)
        assert abs(mid3 - mid0) < 6.0, "a patch that is off still marks the water"
    finally:
        vk_renderer.sim_time = None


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


def test_underwater_murk_takes_the_hue_of_what_is_under_it(vk_renderer):
    """A yellow slab 2 m under the sea, seen from straight over it. The scalar
    murk dims it and leaves it yellow, which is why it read as lying at the
    surface. A per-channel murk takes its red first, and the ambient falloff
    takes the sky's fill off it; neither touches the open water beside it, and
    the scalar call renders what it rendered before either existed."""
    skip_without_ray_tracing(vk_renderer)                 # the slab is seen through a refraction ray
    scene = tp.Scene()
    scene.background = 0x9db4d0
    scene.add(tp.HemisphereLight(0xffffff, 0x808080, 1.0))
    sun = tp.DirectionalLight(0xffffff, 2.0)
    sun.position.set(2, 6, 1)
    scene.add(sun)
    scene.add(tp.Ocean(size=200.0, resolution=128, fft_size=256, wind_speed=2.0, choppiness=0.0))
    mat = tp.MeshStandardMaterial()
    mat.color = tp.Color(0.85, 0.65, 0.02)
    mat.roughness = 0.8
    slab = tp.Mesh(tp.BoxGeometry(8.0, 0.5, 8.0), mat)
    slab.position.set(0, -2.25, 0)                       # its top face 2 m down
    scene.add(slab)
    cam = tp.PerspectiveCamera(40, W / H, 0.1, 400)
    cam.position.set(0, 14, 0.01)
    cam.look_at(0, 0, 0)
    colour = tp.Color(0.055, 0.14, 0.125)                # a fjord's green

    def shot():
        """(the slab, the open water beside it) as mean RGB."""
        vk_renderer.reset_temporal_history()
        for _ in range(6):
            vk_renderer.sim_time = 5.0                    # the same sea every time
            vk_renderer.render(scene, cam)
        img = vk_renderer.read_pixels().astype(np.float64)
        return (img[H // 2 - 15:H // 2 + 15, W // 2 - 20:W // 2 + 20].reshape(-1, 3).mean(0),
                img[H // 2 - 15:H // 2 + 15, 4:24].reshape(-1, 3).mean(0))

    assert vk_renderer.underwater_ambient_falloff == 0.0
    assert vk_renderer.underwater_sprite_foreshortening is True
    try:
        vk_renderer.set_fog_water_surface_y(0.0)
        vk_renderer.set_underwater_murk(0.3, colour)
        e = vk_renderer.underwater_murk_extinction
        assert (e.x, e.y, e.z) == pytest.approx((0.3, 0.3, 0.3))
        slab_s, sea_s = shot()
        assert slab_s[0] > sea_s[0] + 25.0, "the slab does not show through 2 m of this murk"

        # three equal extinctions are the scalar murk
        vk_renderer.set_underwater_murk(tp.Vector3(0.3, 0.3, 0.3), colour)
        slab_v, sea_v = shot()
        assert slab_v == pytest.approx(slab_s, abs=0.5) and sea_v == pytest.approx(sea_s, abs=0.5)

        # per channel, from the colour: green keeps 0.3, red gets 0.3 * 0.14 / 0.055
        vk_renderer.set_underwater_murk(0.3, colour, chromatic=1.0)
        e = vk_renderer.underwater_murk_extinction
        assert (e.x, e.y, e.z) == pytest.approx((0.3 * 0.14 / 0.055, 0.3, 0.3 * 0.14 / 0.125), rel=1e-4)
        slab_c, sea_c = shot()
        assert slab_c[0] < slab_s[0] - 25.0, "the per-channel murk left the slab its red"
        assert abs(slab_c[1] - slab_s[1]) < 4.0, "the clearest channel moved"
        assert sea_c == pytest.approx(sea_s, abs=2.0), "the open water changed colour"

        # the sky's fill dies with depth
        vk_renderer.set_underwater_murk(0.3, colour)
        vk_renderer.underwater_ambient_falloff = 1.0
        slab_a, sea_a = shot()
        assert slab_a[1] < slab_s[1] - 6.0, "the ambient falloff left the slab its fill"
        assert sea_a == pytest.approx(sea_s, abs=2.0), "the open water changed with the ambient falloff"
    finally:
        vk_renderer.underwater_ambient_falloff = 0.0
        vk_renderer.set_underwater_murk(0.0)
        vk_renderer.set_fog_water_surface_y(1e30)
        vk_renderer.sim_time = None


def test_depthsensor_pathtraced(vk_renderer):
    skip_without_ray_tracing(vk_renderer)
    # The backend-neutral tp.DepthSensor.scan must work on Vulkan (path-traced
    # through the renderer's TLAS) and reconstruct world-space heights — the same
    # call signature as on GL. Z-up scene: ground top at z=0, a 0.30 m cube on it.
    scene = tp.Scene()
    scene.add(tp.HemisphereLight(0xffffff, 0x404040, 1.0))
    ground = tp.Mesh(tp.BoxGeometry(20, 20, 1.0), tp.MeshStandardMaterial())
    ground.position.set(0, 0, -0.5)                       # top at z=0
    scene.add(ground)
    box = tp.Mesh(tp.BoxGeometry(0.6, 0.6, 0.3), tp.MeshStandardMaterial())
    box.position.set(0, 0, 0.15)                          # top at z=0.30
    scene.add(box)
    cam = tp.PerspectiveCamera(55, W / H, 0.05, 100)
    cam.up.set(0, 0, 1)
    cam.position.set(3, 3, 3)
    cam.look_at(0, 0, 0)
    vk_renderer.render(scene, cam)                        # build the TLAS (required before scan)

    sensor = tp.DepthSensor(fov_y=70, width=96, height=96, near=0.05, far=8.0)
    sensor.range_noise = 0.0                              # exact reconstruction for the assert
    sensor.position.set(0, 0, 3.0)                        # identity rot -> looks straight down (Z-up)
    pts = sensor.scan(vk_renderer, scene)

    assert pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] > 1000
    r = np.hypot(pts[:, 0], pts[:, 1])
    z = pts[:, 2]
    on_box = r < 0.25                                     # squarely over the cube top
    on_ground = (r > 1.0) & (r < 4.0)                     # well off the cube
    assert on_box.sum() > 5 and z[on_box].mean() == pytest.approx(0.30, abs=0.02)
    assert on_ground.sum() > 50 and z[on_ground].mean() == pytest.approx(0.0, abs=0.02)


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


def test_vertex_interop_blas_sizing_validates_clean(vk_renderer):
    """Arming vertex interop on a real-sized mesh must not overrun its BLAS.

    Interop refits build with PREFER_FAST_BUILD, and that lineage is a
    different BVH format from the PREFER_FAST_TRACE one the initial build
    uses — on NVIDIA ~5% LARGER over the same geometry (345856 vs 329600 B
    measured at 5120 triangles). Before buildBlasFor sized interop records'
    storage for the max of both lineages, every armed frame built past the
    end of the structure: VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-
    10126 with the layers on, silent heap corruption surfacing as
    VK_ERROR_DEVICE_LOST without them. test_vertex_interop_cuda_write never
    sees this because its 8-triangle capacity is too small for the two
    lineages' sizes to diverge; an icosphere at subdivision 4 is comfortably
    past the crossover.

    No CUDA needed — the overrun is in the renderer's own refit, not the
    producer's write, so a no-op on_frame reproduces it. Meaningful ONLY
    under THREEPP_VULKAN_VALIDATION=1: the assertion is "zero validation
    errors", so the test skips (rather than passing vacuously) when the
    layer is not active.
    """
    skip_without_ray_tracing(vk_renderer)
    if not tp.vulkan_validation_active():
        pytest.skip("validation layer not active - run with THREEPP_VULKAN_VALIDATION=1")

    geom = tp.IcosahedronGeometry(1.0, 4)               # 5120 triangles
    mesh = tp.Mesh(geom, tp.MeshStandardMaterial())
    scene = tp.Scene()
    scene.background = 0x000000
    scene.add(mesh)
    scene.add(tp.AmbientLight(0xffffff, 3.0))
    cam = tp.PerspectiveCamera(55, W / H, 0.1, 100)
    cam.position.set(0, 0, 4)
    cam.look_at(0, 0, 0)

    vk_renderer.render(scene, cam)                      # builds the record
    handles = None
    for _ in range(4):                                  # poll, as the API documents
        handles = vk_renderer.enable_vertex_interop(mesh, lambda: None)
        if handles is not None:
            break
        vk_renderer.render(scene, cam)                  # let the unpacked rebuild land
    if handles is None:
        pytest.skip("vertex interop unavailable (no external-memory support)")

    err0 = tp.vulkan_validation_error_count()
    try:
        # Every armed frame records a PREFER_FAST_BUILD build into the
        # record's storage (the flags flip away from the initial FAST_TRACE
        # build forces MODE_BUILD on the first one), so a handful of frames
        # is plenty to trip an undersized allocation.
        for _ in range(6):
            vk_renderer.render(scene, cam)
    finally:
        vk_renderer.disable_vertex_interop(mesh)        # drains the device
    assert tp.vulkan_validation_error_count() == err0, \
        "BLAS refit under vertex interop raised validation errors " \
        "(storage too small for the FAST_BUILD lineage?)"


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


def test_scan_lidar_returns_the_clean_leg_of_a_paired_trace(vk_renderer):
    """scan_lidar promises the dict PathTracedLidarSensor.scan() returns, and that dict carries
    the clean leg of a paired trace under 'clean'. It used to pay for the second trace and
    leave the leg out, so ['clean'] was a KeyError."""
    skip_without_ray_tracing(vk_renderer)
    scene, cam = make_scene()                             # unit box at the origin
    vk_renderer.render(scene, cam)                        # build the TLAS
    org = np.zeros((64, 3), np.float32)
    org[:, 2] = 3.0
    org[:, 0] = np.linspace(-0.3, 0.3, 64)
    dirs = np.tile(np.float32([0, 0, -1]), (64, 1))

    plain = vk_renderer.scan_lidar(org, dirs, tp.LidarParams())
    assert "clean" not in plain                           # only a paired trace has one

    params = tp.LidarParams()
    params.paired_clean_trace = True
    paired = vk_renderer.scan_lidar(org, dirs, params)
    assert set(paired) == set(plain) | {"clean"}
    assert set(paired["clean"]) == set(plain)             # the same dict layout, row for row
    for key, column in paired["clean"].items():
        assert column.shape == paired[key].shape
    assert (paired["clean"]["return_no"] > 0).sum() > 32  # the clean leg hit the box too


def test_resident_mesh_shown_before_its_hidden_admission_lands_draws(vk_renderer):
    """A mesh that arrives hidden (resident) is admitted over the frames after
    it; shown by its own visible flag before that has landed (a staged terrain
    tile swapping in early), its first show is admitted on the spot. Until the
    fix it was flipped visible in place with no record and drew NOTHING until
    the admission landed: a hole where the tile should be."""
    skip_without_ray_tracing(vk_renderer)
    scene, cam = make_scene()
    for _ in range(3):
        vk_renderer.render(scene, cam)
    before = vk_renderer.render_aov(scene, cam, "rgb").astype(np.int16)
    mat = tp.MeshStandardMaterial()
    mat.map = tp.data_texture(np.full((1024, 1024, 4), (40, 220, 60, 255), np.uint8), True)  # a long encode
    m = tp.Mesh(tp.SphereGeometry(0.9, 48, 24), mat)
    m.position.set(0.0, 0.6, 0.6)
    m.visible = False
    m.resident = True
    scene.add(m)
    s0 = vk_renderer.tlas_stats
    vk_renderer.render(scene, cam)                        # placed, its admission deferred
    s1 = vk_renderer.tlas_stats
    m.visible = True                                      # shown before it could land
    shown = vk_renderer.render_aov(scene, cam, "rgb").astype(np.int16)
    s2 = vk_renderer.tlas_stats
    assert s1["admissions_deferred"] - s0["admissions_deferred"] == 1
    assert s2["admissions_landed"] == s1["admissions_landed"], "it landed hidden: the case was not exercised"
    changed = (np.abs(shown - before).max(axis=2) > 24).mean()
    assert changed > 0.05, f"the mesh drew nothing on its first show ({changed:.3f} of the pixels changed)"


def test_lidar_ids_of_a_mesh_streamed_in_later(vk_renderer):
    """A mesh added after the scene's first frame is admitted by a slot edit,
    not a rebuild, and its lidar instance id is filled once the draw builder
    has numbered it (the frame after it first draws). Until 2026-10-20 the
    slot path left it 0 for good: every lidar return off streamed-in content
    (a twin's terrain cells, a CellStreamer forest) reported instance id 0."""
    skip_without_ray_tracing(vk_renderer)
    scene, cam = make_scene()                             # unit box at the origin
    for _ in range(3):
        vk_renderer.render(scene, cam)
    org = np.zeros((32, 3), np.float32)
    org[:, 2] = 3.0
    org[:, 0] = np.linspace(-0.2, 0.2, 32)
    dirs = np.tile(np.float32([0, 0, -1]), (32, 1))
    box = vk_renderer.scan_lidar(org, dirs, tp.LidarParams())
    box_ids = set(box["instance_id"][box["return_no"] > 0].tolist())
    assert box_ids and 0 not in box_ids
    s0 = vk_renderer.tlas_stats
    streamed = tp.Mesh(tp.BoxGeometry(1.2, 1.2, 0.2), tp.MeshStandardMaterial())
    streamed.position.set(0, 0, 1.2)                      # in front of the box
    scene.add(streamed)
    for _ in range(3):
        vk_renderer.render(scene, cam)
    assert vk_renderer.tlas_stats["structural_rebuilds"] == s0["structural_rebuilds"]
    r = vk_renderer.scan_lidar(org, dirs, tp.LidarParams())
    hits = r["return_no"] > 0
    assert hits.sum() > 16
    ids = set(r["instance_id"][hits].tolist())
    assert 0 not in ids, "a mesh streamed in after the first frame reports lidar id 0"
    assert not (ids & box_ids), "the beams should stop at the streamed mesh, in front of the box"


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


def test_event_camera_source_final(vk_renderer):
    """The 'final' source: the detector reads the presented frame (box-averaged
    to the sensor), so a STATIC scene settles to ~nothing once TAA converges,
    a moving edge still fires, and the switch itself is not a burst."""
    scene, cam = make_scene()
    box = scene.children[0]
    assert vk_renderer.event_camera_source == "shaded"
    vk_renderer.event_camera_source = "final"
    vk_renderer.set_event_camera_params(threshold=0.15, decay=0.85)
    vk_renderer.set_event_camera_resolution(64, 48)
    vk_renderer.event_camera_enabled = True
    try:
        assert vk_renderer.event_camera_source == "final"
        for _ in range(12):                     # reference latch + TAA settle
            vk_renderer.render(scene, cam)
        quiet = 0
        for _ in range(6):                      # static: the picture converged
            vk_renderer.render(scene, cam)
            ev, _ = vk_renderer.read_event_stream()
            quiet += len(ev)
        assert quiet <= 6 * 64 * 48 * 0.01, \
            f"static scene fired {quiet} events over 6 frames on the final source"
        moving = 0
        for i in range(6):                      # a spinning box: edges fire
            box.rotation.y = 0.35 * (i + 1)
            vk_renderer.render(scene, cam)
            ev, _ = vk_renderer.read_event_stream()
            moving += len(ev)
        assert moving > quiet, "a spinning box fired no events on the final source"
        with pytest.raises(ValueError):
            vk_renderer.event_camera_source = "beauty"
    finally:
        vk_renderer.event_camera_enabled = False
        vk_renderer.event_camera_source = "shaded"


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
def test_frame_interop_color_is_the_scene_capture(vk_frames):
    """The Color channel is the post-TAA, pre-overlay picture -- exactly the one
    read_scene_pixels() returns, in the swapchain's own byte order. Recorded at
    the same point in the frame, so this is byte equality, and it is what pins
    the recording site: composited overlays or a picture-in-picture view would
    show up here and nowhere else."""
    from threepp.torch_frames import FrameTensors

    renderer, scene, cam, _ = vk_frames
    renderer.scene_capture = True
    frames = FrameTensors(renderer, 0, ("color",))
    try:
        renderer.render(scene, cam)
        frames.sync()
        got = frames.color.clone().cpu().numpy()
        host = renderer.read_scene_pixels()          # (H, W, 3), RGB
        assert got.shape[:2] == host.shape[:2]
        rgb = got[..., [2, 1, 0]] if frames.bgra else got[..., :3]
        assert np.array_equal(rgb, host)
    finally:
        frames.close()
        renderer.scene_capture = False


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


@needs_cuda_torch
def test_frame_interop_rejects_a_stale_view(vk_frames):
    """A handle that never existed exports nothing -- the same rule
    read_view_gbuffer_aov follows, for the same reason: a frame attributed to
    the wrong camera is worse than no frame."""
    from threepp.torch_frames import FrameInteropUnavailable, FrameTensors

    renderer, _, _, _ = vk_frames
    assert renderer.enable_frame_interop(9999, ["depth"]) == []
    with pytest.raises(FrameInteropUnavailable):
        FrameTensors(renderer, 9999, ("depth",))
    with pytest.raises(ValueError):
        FrameTensors(renderer, 0, ("not_a_channel",))


@needs_cuda_torch
def test_frame_interop_inside_the_frame_is_that_frame(vk_canvas, vk_renderer):
    """sync_frame_interop() inside the animate body finishes the frame, so the
    tensors hold what was just rendered; it waited for the frame before. Right
    after arming they hold zeros: only a later render() copies into them."""
    from threepp.torch_frames import FrameTensors

    scene, cam = make_scene()
    vk_renderer.render(scene, cam)
    with FrameTensors(vk_renderer, 0, ("color", "depth")) as frames:
        assert not frames.depth.any() and not frames.color.any()
        for _ in range(2):
            vk_renderer.render(scene, cam)
        cam.position.set(-3.0, 0.5, 1.0)
        cam.look_at(0, 0, 0)
        got = {}

        def render_then_sync():
            vk_renderer.render(scene, cam)
            assert frames.sync()
            got["depth"] = frames.depth.cpu().numpy().copy()

        assert vk_canvas.animate_once(render_then_sync)
        np.testing.assert_array_equal(got["depth"], _host_aov(vk_renderer, "depth", 0))


@pytest.mark.parametrize("call", ["disable", "enable again"])
def test_frame_interop_can_be_changed_inside_the_frame(vk_canvas, vk_renderer, call):
    """The open frame has recorded copies into the exported buffers, so freeing
    them there (disable, or arming again) submits that frame first. It used to
    leave an invalid command buffer behind, and its submit lost the device."""
    scene, cam = make_scene()
    vk_renderer.render(scene, cam)
    if not vk_renderer.enable_frame_interop(0, ["depth"]):
        pytest.skip("no external-memory support")
    try:
        vk_renderer.render(scene, cam)
        errors = tp.vulkan_validation_error_count()

        def render_then_change():
            vk_renderer.render(scene, cam)
            if call == "disable":
                vk_renderer.disable_frame_interop(0)
            else:
                assert vk_renderer.enable_frame_interop(0, ["depth"])

        assert vk_canvas.animate_once(render_then_change)
        for _ in range(3):
            vk_renderer.render(scene, cam)
        assert vk_renderer.read_pixels().any()
        assert tp.vulkan_validation_error_count() == errors
    finally:
        vk_renderer.disable_frame_interop(0)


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
    for _ in range(40):  # five full sweeps of the finest window
        r.render(scene, camera)
    g0 = r.probe_grid()
    assert g0 is not None
    sp, dims = np.array(g0["spacing"]), np.array(g0["dims"])
    assert np.allclose(sp, 1.0), f"a 2 km ground is far beyond the scene fit; finest cascade spacing {sp}"
    origin0, sh0 = np.array(g0["origin"]), np.array(g0["sh"])
    hist0 = sh0[:, 1, 3]
    assert (hist0 > 0).all(), "every slot of the finest window updated at least once in 40 frames"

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


def _settled_rgb(renderer, scene, cam, frames=10):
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


def test_ray_shadow_from_lets_a_faded_out_proxy_cast(vk_renderer):
    """Object3D.ray_shadow_from: an instance wholly beyond it casts even while
    its LOD fade hides it from the raster (a far impostor carrying the shadow
    of a tree drawn by another mesh); nearer than it, it casts nothing."""
    skip_without_ray_tracing(vk_renderer)
    scene, cam, box = _shadow_scene()
    # The references: the box drawn, with and without its shadow (the box's own
    # pixels match, so only the shadow on the ground tells them apart).
    with_shadow = _settled_rgb(vk_renderer, scene, cam)
    box.ray_cast_shadow = False
    probe = _ShadowProbe(vk_renderer, scene, cam, with_shadow, _settled_rgb(vk_renderer, scene, cam))
    scene.remove(box)
    proxy = tp.InstancedMesh(tp.BoxGeometry(1.5, 4.0, 1.5), tp.MeshStandardMaterial(), 1)
    proxy.set_matrices(np.array([[[1, 0, 0, 0], [0, 1, 0, 2.0], [0, 0, 1, 0], [0, 0, 0, 1]]], np.float32))
    scene.add(proxy)
    assert probe.shadowed()
    # Faded out, the box is drawn by no pixel and hit by no ray.
    proxy.set_fades(np.zeros(1, np.float32))
    assert not probe.shadowed()
    proxy.ray_shadow_from = 2.0
    assert probe.shadowed(), "the proxy past ray_shadow_from cast no shadow"
    proxy.ray_shadow_from = 50.0
    assert not probe.shadowed()


def test_ray_budget_knobs_round_trip_and_count_rays(vk_renderer):
    """The shade's ray budget: sun_soft_distance, fog_march_steps (clamped to
    1..64) and fog_march_rt_range keep their defaults until set, and
    count_rays adds the per-category ray counts to frame_timings; the fog
    march's count follows fog_march_steps."""
    r = vk_renderer
    assert r.sun_soft_distance == 0.0 and r.fog_march_steps == 16 and r.fog_march_rt_range == 0.0
    assert r.count_rays is False
    assert "rays_sun" not in r.frame_timings
    r.fog_march_steps = 0
    assert r.fog_march_steps == 1
    r.fog_march_steps = 200
    assert r.fog_march_steps == 64
    r.fog_march_steps = 16
    skip_without_ray_tracing(r)
    scene, cam, _box = _shadow_scene()
    r.set_height_fog(density=0.02, base_y=0.0, falloff=50.0, noise_amount=0.0)
    r.count_rays = True
    try:
        def fog_rays(frames=4):
            for _ in range(frames):
                r.render(scene, cam)
            return r.frame_timings
        t16 = fog_rays()
        keys = ("rays_sun", "rays_soft_sun", "rays_translucency", "rays_fog", "rays_gi",
                "rays_reflections", "rays_other")
        assert all(k in t16 for k in keys) and t16["rays_total"] == sum(t16[k] for k in keys)
        assert t16["rays_sun"] > 0 and t16["rays_fog"] > 0
        r.fog_march_steps = 4
        t4 = fog_rays()
        assert 0.15 < t4["rays_fog"] / t16["rays_fog"] < 0.35, (t4["rays_fog"], t16["rays_fog"])
        r.fog_march_rt_range = 5.0
        assert fog_rays()["rays_fog"] > 0
        # Half resolution: a quarter of the rays, in a pass of its own.
        r.fog_march_rt_range = 0.0
        full = fog_rays()["rays_fog"]
        assert r.fog_march_half_res is False
        r.fog_march_half_res = True
        half = fog_rays()
        assert 0.2 < half["rays_fog"] / full < 0.3, (half["rays_fog"], full)
        assert half["fog_march_ms"] > 0.0
    finally:
        r.count_rays = False
        r.fog_march_steps = 16
        r.fog_march_rt_range = 0.0
        r.fog_march_half_res = False
        r.set_height_fog(density=0.0)
    assert "rays_sun" not in r.frame_timings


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


_ZERO_NORMALS = textwrap.dedent("""
    import json, math, os, sys
    if not os.environ.get("THREEPP_TEST_INSTALLED"):
        sys.path.insert(0, ROOT)
    import numpy as np
    import threepp as tp

    W, H = 320, 240
    canvas = tp.Canvas("vk-test-zero-normals", width=W, height=H, headless=True, vsync=False)
    renderer = tp.VulkanRenderer(canvas)
    scene = tp.Scene()
    scene.background = 0x000000
    cam = tp.PerspectiveCamera(40, W / H, 0.1, 100)
    cam.position.set(0, 2.2, 8)
    cam.look_at(0, -0.6, 0)
    sun = tp.DirectionalLight(0xffffff, 3.0)
    sun.position.set(0, 2.2, 8)                          # along the view: a normal facing the camera is lit
    scene.add(sun)

    FLOOR = -1.15
    mirror = tp.MeshStandardMaterial()
    mirror.color = 0xe6e6e6
    mirror.roughness = 0.02
    mirror.metalness = 1.0
    floor = tp.Mesh(tp.PlaneGeometry(14, 14), mirror)
    floor.rotation.x = -math.pi / 2
    floor.position.y = FLOOR
    scene.add(floor)

    for x, zeroed in ((-1.6, True), (1.6, False)):
        geometry = tp.SphereGeometry(1.0, 64, 32)
        if zeroed:
            geometry.set_attribute("normal", np.zeros_like(geometry.get_attribute("normal")))
        chalk = tp.MeshStandardMaterial()
        chalk.color = 0xcccccc
        chalk.roughness = 1.0
        ball = tp.Mesh(geometry, chalk)
        ball.position.set(x, 0, 0)
        scene.add(ball)

    for _ in range(16):
        renderer.render(scene, cam)
    luma = renderer.read_pixels()[..., :3].astype(np.float64).mean(axis=2)
    vp = cam.projection_matrix.to_numpy() @ cam.matrix_world_inverse.to_numpy()

    def patch(x, y):
        clip = vp @ np.array([x, y, 0.0, 1.0])
        px = int((clip[0] / clip[3] * 0.5 + 0.5) * W)
        py = int((0.5 - clip[1] / clip[3] * 0.5) * H)
        return float(luma[py - 6:py + 7, px - 6:px + 7].mean())

    print(json.dumps({"ray_tracing": renderer.ray_tracing,
                      "seen": [patch(-1.6, 0.0), patch(1.6, 0.0)],
                      "mirrored": [patch(-1.6, 2 * FLOOR), patch(1.6, 2 * FLOOR)]}))
""")


def test_a_vertex_normal_with_no_length_shades_from_the_triangle():
    """A mesh whose vertex normals are all zero is shaded from its triangles' own normals, facing the
    viewer, where the camera sees it (gbuffer.frag) and where a ray hits it (hit_fetch.glsl): a ball with
    zeroed normals is lit like the ball beside it, and so is its image in a mirror floor. Without the
    stand-in the normal is NaN and the ball is black; with its sign wrong the ball is unlit.

    Run in a child process under THREEPP_NO_PACK=1, which is read once per process: a packed normal is an
    octahedral pair, whose encoder turns a zero vector into +Z before a shader sees it. The float normals
    a producer writes (interop, skinning) are the ones that arrive as they are."""
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "-c", f"ROOT = {str(root)!r}\n" + _ZERO_NORMALS],
                         capture_output=True, text=True, timeout=300,
                         env={**os.environ, "THREEPP_NO_PACK": "1"})
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout.splitlines()[-1])

    zeroed, whole = result["seen"]
    assert whole > 80.0, f"the untouched ball is not lit: {result}"
    assert zeroed == pytest.approx(whole, rel=0.1), f"seen by the camera: {result}"
    if result["ray_tracing"]:
        zeroed, whole = result["mirrored"]
        assert whole > 60.0, f"the mirror shows no ball: {result}"
        assert zeroed == pytest.approx(whole, rel=0.1), f"seen in the mirror: {result}"


def _red(pixels):
    p = pixels.astype(int)
    return int(((p[..., 0] > 200) & (p[..., 1] < 60) & (p[..., 2] < 60)).sum())


def test_text_on_screen(vk_canvas, vk_renderer):
    font, cam = tp.FontLoader().default_font(), tp.PerspectiveCamera(50, W / H, 0.1, 100)
    cam.position.z = 5
    scene = tp.Scene()
    scene.background = tp.Background(0x0000ff)

    # a TextOverlay is drawn with its scene, outside an animate loop too
    text = tp.TextOverlay(scale=1)
    scene.add(text)
    label = text.add_text("HHH", tp.TextPlace.Center, size=60, color=0xff0000)
    vk_renderer.render(scene, cam)
    with_label = _red(vk_renderer.read_pixels())
    assert with_label > 500

    # render_order decides between screen-space sprites, not the order they were added in
    panel = tp.Sprite(tp.SpriteMaterial())
    panel.material.map = tp.data_texture(np.full((4, 4, 4), 255, np.uint8))
    panel.material.color = 0x008000
    panel.screen_space = True
    panel.screen_anchor.set(0.5, 0.5)
    panel.scale.set(200, 100, 1)
    scene.add(panel)
    vk_renderer.render(scene, cam)
    assert _red(vk_renderer.read_pixels()) == 0
    panel.render_order = -1
    vk_renderer.render(scene, cam)
    assert _red(vk_renderer.read_pixels()) > 0.9 * with_label
    scene.remove(panel)

    label.visible = False
    vk_renderer.render(scene, cam)
    assert _red(vk_renderer.read_pixels()) == 0

    # a HUD scene over the picture: the recipe the GL renderer takes, in an open frame
    hud, hud_cam = tp.Scene(), tp.OrthographicCamera(0, W, H, 0, -10, 10)
    title = tp.Text2D(font, "HHH", size=60)
    title.set_color(0xff0000)
    title.position.set(20, 20, 0)
    hud.add(title)

    def both():
        vk_renderer.auto_clear = True
        vk_renderer.render(scene, cam)
        vk_renderer.auto_clear = False
        vk_renderer.render(hud, hud_cam)

    try:
        for _ in range(3):
            vk_canvas.animate_once(both)
        picture = vk_renderer.read_pixels()
        assert _red(picture) > 500
        assert picture[5, W - 5, 2] > 200          # the scene is still behind it

        # outside one it would replace the picture, so it says so
        with pytest.raises(RuntimeError, match="animate"):
            vk_renderer.render(hud, hud_cam)
    finally:
        vk_renderer.auto_clear = True
