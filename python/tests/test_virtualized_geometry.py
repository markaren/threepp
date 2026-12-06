"""Virtualized geometry: cluster LOD and a GPU cull for static meshes (VulkanRenderer.virtualized_*).

Skips on a build without the Vulkan backend. DLSS is off so that frames are deterministic. Meshes under 20 000
triangles are not virtualized, so these scenes use a 129 600-triangle sphere, a 20 000-triangle ground, and an
InstancedMesh of 1 472-triangle spheres.
"""
import math

import numpy as np
import pytest

import threepp as tp

pytestmark = pytest.mark.skipif(not tp.HAS_VULKAN, reason="built without the Vulkan backend")

W, H = 320, 240


@pytest.fixture(scope="module")
def renderer():
    canvas = tp.Canvas("vgeo-test", width=W, height=H, headless=True, vsync=False)
    r = tp.VulkanRenderer(canvas, flush_frames=1)
    r.dlss = False
    r.dlss_ray_reconstruction = False
    r.virtualized_cache_dir = ""
    return r


def lit_scene():
    scene = tp.Scene()
    scene.background = 0x9fb8d0
    scene.add(tp.HemisphereLight(0xcfe0ff, 0x4a4030, 0.6))
    sun = tp.DirectionalLight(0xfff2e0, 3.0)
    sun.position.set(-0.45, 0.75, 0.35)
    scene.add(sun)
    return scene


def sphere_scene():
    scene = lit_scene()
    mat = tp.MeshStandardMaterial()
    mat.color = 0xc08040
    mat.roughness = 0.7
    scene.add(tp.Mesh(tp.SphereGeometry(1.0, 360, 180), mat))
    ground = tp.Mesh(tp.PlaneGeometry(40, 40, 100, 100), tp.MeshStandardMaterial())
    ground.rotation.x = -math.pi / 2
    ground.position.y = -1.0
    scene.add(ground)
    return scene


def camera(distance):
    cam = tp.PerspectiveCamera(50.0, W / H, 0.1, 500.0)
    cam.position.set(0.0, 0.6 * distance, distance)
    cam.look_at(0.0, 0.0, 0.0)
    return cam


def frames(r, scene, cam, n=3):
    for _ in range(n):
        r.render(scene, cam)


def ready(r, scene, cam):
    """The scene's hierarchies built and in use. The first frame of a scene is what starts them."""
    r.render(scene, cam)
    r.wait_for_virtualization()
    frames(r, scene, cam, 6)


def aovs(r, scene, cam):
    """One frame's G-buffer and picture. The temporal history is restarted first, so the sub-pixel jitter is the same
    whenever this is called: two calls on the same scene differ only by what was drawn."""
    frames(r, scene, cam, 2)
    r.reset_temporal_history()
    r.render(scene, cam)
    return {k: np.asarray(v) for k, v in r.read_aovs_typed(scene, cam, ["rgb", "depth", "normals", "instance_ids"]).items()}


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)


def test_defaults(renderer):
    assert renderer.virtualized_geometry is True
    assert renderer.virtualized_error_px == pytest.approx(1.0)
    assert renderer.virtualized_min_triangles == 20000
    assert renderer.virtualized_simplification is True


def test_small_meshes_are_not_virtualized(renderer):
    scene = lit_scene()
    scene.add(tp.Mesh(tp.BoxGeometry(1, 1, 1), tp.MeshStandardMaterial()))
    cam = camera(4.0)
    frames(renderer, scene, cam)
    renderer.wait_for_virtualization()
    frames(renderer, scene, cam)
    st = renderer.virtualized_stats
    assert st["hierarchies_in_flight"] == 0
    assert st["runs_drawn"] == 0


def test_hierarchy_lands_and_the_cluster_path_draws(renderer):
    scene = sphere_scene()
    cam = camera(5.0)
    renderer.render(scene, cam)  # the first frame builds the scene; a mesh without a hierarchy draws the ordinary way
    assert renderer.virtualized_stats["runs_drawn"] == 0
    renderer.wait_for_virtualization()
    frames(renderer, scene, cam)
    st = renderer.virtualized_stats
    assert st["hierarchies_failed"] == 0
    assert st["hierarchies_built"] >= 2
    assert st["runs_drawn"] >= 2
    assert st["triangles_drawn"] > 0
    assert st["list_overflows"] == 0


def test_level_zero_is_the_standard_image(renderer):
    scene = sphere_scene()
    cam = camera(5.0)
    renderer.virtualized_geometry = False
    standard = aovs(renderer, scene, cam)
    renderer.virtualized_geometry = True
    renderer.wait_for_virtualization()
    renderer.virtualized_error_px = 0.0
    try:
        cut = aovs(renderer, scene, cam)
        frames(renderer, scene, cam, 6)
        assert renderer.virtualized_stats["triangles_drawn"] > 0
    finally:
        renderer.virtualized_error_px = 1.0
    # what the G-buffer holds is what the standard path draws: the same triangles in another order, no equal-depth ties here
    assert np.array_equal(standard["depth"], cut["depth"])
    assert np.array_equal(standard["normals"], cut["normals"])
    assert np.array_equal(standard["instance_ids"], cut["instance_ids"])
    assert np.abs(standard["rgb"].astype(int) - cut["rgb"].astype(int)).max() <= 2


def test_one_pixel_of_error_draws_far_fewer_triangles_and_looks_the_same(renderer):
    scene = sphere_scene()
    cam = camera(14.0)  # the sphere covers about a hundred pixels across
    renderer.virtualized_geometry = True
    renderer.virtualized_error_px = 0.0
    ready(renderer, scene, cam)
    full = aovs(renderer, scene, cam)
    frames(renderer, scene, cam, 6)  # the statistics are a few frames behind
    tris_full = renderer.virtualized_stats["triangles_drawn"]
    renderer.virtualized_error_px = 1.0
    cut = aovs(renderer, scene, cam)
    frames(renderer, scene, cam, 6)
    tris_cut = renderer.virtualized_stats["triangles_drawn"]
    assert tris_full > 100000
    assert tris_cut < tris_full // 8, (tris_cut, tris_full)
    assert renderer.virtualized_stats["list_overflows"] == 0
    assert psnr(full["rgb"], cut["rgb"]) > 35.0
    ok = np.isfinite(full["depth"]) & np.isfinite(cut["depth"])
    rel = np.abs(full["depth"][ok] - cut["depth"][ok]) / np.maximum(full["depth"][ok], 1e-6)
    assert np.percentile(rel, 99) < 0.01


def far_small_scene():
    """Five thousand 1 472-triangle spheres, a pixel or so across from the camera of the test: dots on a field."""
    scene = lit_scene()
    n = 5000
    rng = np.random.default_rng(11)
    m = np.zeros((n, 16), np.float32)
    m[:, 0] = m[:, 5] = m[:, 10] = rng.uniform(0.8, 1.2, n)
    m[:, 12] = rng.uniform(-100, 100, n)
    m[:, 14] = rng.uniform(-100, 100, n)
    m[:, 15] = 1.0
    mat = tp.MeshStandardMaterial()
    mat.color = 0x3f6b2a
    inst = tp.InstancedMesh(tp.SphereGeometry(1.0, 32, 24), mat, n)
    inst.set_matrices(m)
    scene.add(inst)
    return scene


def test_a_far_small_object_keeps_its_screen_coverage(renderer):
    scene = far_small_scene()
    cam = camera(260.0)  # the spheres are 0.6 to 1.3 pixels in radius
    renderer.virtualized_geometry = False
    standard = aovs(renderer, scene, cam)
    renderer.virtualized_geometry = True
    renderer.virtualized_error_px = 1.0
    ready(renderer, scene, cam)
    cut = aovs(renderer, scene, cam)
    frames(renderer, scene, cam, 6)
    st = renderer.virtualized_stats
    covered = float(np.mean(standard["instance_ids"] != 0))
    kept = float(np.mean(cut["instance_ids"] != 0))
    assert covered > 0.05  # the spheres are in the picture
    # one pixel of error is most of an object this small: its coarsest levels (a tetrahedron, a handful of triangles)
    # cover a fraction of what it does, and the tolerance of a small object is a share of its size instead
    assert kept > 0.9 * covered, (kept, covered)
    assert st["triangles_drawn"] < 5000 * 1472 // 4, st["triangles_drawn"]
    assert st["list_overflows"] == 0


def test_hiding_a_mesh_takes_it_out_of_the_cluster_draw(renderer):
    scene = sphere_scene()
    cam = camera(5.0)
    renderer.virtualized_geometry = True
    ready(renderer, scene, cam)
    shown = renderer.virtualized_stats["triangles_drawn"]
    assert shown > 0
    for child in list(scene.children):
        if isinstance(child, tp.Mesh):
            child.visible = False
    frames(renderer, scene, cam, 6)
    assert renderer.virtualized_stats["triangles_drawn"] == 0
    assert renderer.virtualized_stats["runs_drawn"] == 0
    for child in list(scene.children):
        if isinstance(child, tp.Mesh):
            child.visible = True
    frames(renderer, scene, cam, 6)
    assert renderer.virtualized_stats["triangles_drawn"] > 0


def instanced_scene():
    scene = lit_scene()
    n = 400
    rng = np.random.default_rng(3)
    m = np.zeros((n, 16), np.float32)
    m[:, 0] = m[:, 5] = m[:, 10] = rng.uniform(0.3, 0.6, n)
    m[:, 12] = rng.uniform(-6, 6, n)
    m[:, 13] = rng.uniform(-1, 1, n)
    m[:, 14] = rng.uniform(-12, 0, n)
    m[:, 15] = 1.0
    mat = tp.MeshStandardMaterial()
    mat.color = 0x3f6b2a
    inst = tp.InstancedMesh(tp.SphereGeometry(1.0, 32, 24), mat, n)
    inst.set_matrices(m)
    scene.add(inst)
    return scene, inst, m


def test_instanced_spans_are_virtualized(renderer):
    scene, _, _ = instanced_scene()
    cam = camera(6.0)
    renderer.virtualized_geometry = False
    standard = aovs(renderer, scene, cam)
    renderer.virtualized_geometry = True
    renderer.wait_for_virtualization()
    renderer.virtualized_error_px = 0.0
    try:
        cut = aovs(renderer, scene, cam)
        frames(renderer, scene, cam, 6)
        st = renderer.virtualized_stats
    finally:
        renderer.virtualized_error_px = 1.0
    assert st["runs_drawn"] >= 1
    assert st["triangles_drawn"] > 100000
    covered = float(np.mean(standard["instance_ids"] != 0))
    assert covered > 0.05  # the spheres are in the picture
    # the same spheres as the standard draw: a pixel may differ where two of them are at exactly equal depth
    assert float(np.mean(standard["depth"] != cut["depth"])) < 1e-3
    assert float(np.mean(standard["normals"] != cut["normals"])) < 1e-3


def test_moving_instances_follow_their_matrices(renderer):
    scene, inst, m = instanced_scene()
    cam = camera(6.0)
    renderer.virtualized_geometry = True
    ready(renderer, scene, cam)
    before = aovs(renderer, scene, cam)["depth"]
    assert renderer.virtualized_stats["runs_drawn"] >= 1
    moved = m.copy()
    moved[:, 12] += 3.0  # every sphere three metres to the right
    inst.set_matrices(moved)
    after = aovs(renderer, scene, cam)["depth"]
    assert not np.array_equal(before, after)
    assert renderer.virtualized_stats["triangles_drawn"] > 0
    inst.set_matrices(m)
    again = aovs(renderer, scene, cam)["depth"]
    assert np.array_equal(before, again)


def test_the_disk_cache_serves_a_scene_that_comes_back(renderer, tmp_path):
    renderer.virtualized_cache_dir = str(tmp_path)
    try:
        before = renderer.virtualized_stats["cache_hits"]
        for _ in range(2):  # the second scene has new geometry objects with the same content
            scene = sphere_scene()
            cam = camera(5.0)
            renderer.render(scene, cam)
            renderer.wait_for_virtualization()
            frames(renderer, scene, cam)
        assert any(tmp_path.iterdir())
        assert renderer.virtualized_stats["cache_hits"] >= before + 2
    finally:
        renderer.virtualized_cache_dir = ""
