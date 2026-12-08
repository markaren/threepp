"""Virtualized geometry: cluster LOD and a GPU cull for static meshes (VulkanRenderer.virtualized_*).

Skips on a build without the Vulkan backend. DLSS is off so that frames are deterministic. Meshes under 20 000
triangles are not virtualized, so these scenes use a 129 600-triangle sphere, a 20 000-triangle ground, and an
InstancedMesh of 1 472-triangle spheres.
"""
import gc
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


def test_a_draw_range_that_stops_short_is_drawn_from_the_meshs_own_triangles(renderer):
    """A hierarchy is of the whole geometry. A geometry whose draw range is changed after it has landed draws the range, the
    standard way, for as long as it is short; the whole range is drawn from clusters again."""
    scene = lit_scene()
    material = tp.MeshStandardMaterial()
    material.color = 0xc08040
    geometry = tp.SphereGeometry(1.0, 360, 180)
    scene.add(tp.Mesh(geometry, material))
    cam = camera(5.0)
    renderer.virtualized_geometry = True
    ready(renderer, scene, cam)
    assert renderer.virtualized_stats["runs_drawn"] == 1
    indices = len(geometry.get_index())
    geometry.set_draw_range(0, indices // 2)
    frames(renderer, scene, cam, 6)
    assert renderer.virtualized_stats["runs_drawn"] == 0
    geometry.set_draw_range(indices // 4, indices // 2)  # a start
    frames(renderer, scene, cam, 6)
    assert renderer.virtualized_stats["runs_drawn"] == 0
    geometry.set_draw_range(0, indices)
    frames(renderer, scene, cam, 6)
    assert renderer.virtualized_stats["runs_drawn"] == 1


def test_with_occlusion_culling_the_clusters_draw_and_the_picture_is_the_same(renderer):
    """Occlusion culling draws last frame's visible set, builds a depth pyramid from it, tests the other records against it
    and draws the newly visible. The virtualized meshes have no command for it; their clusters are drawn in the first
    phase, so the pyramid holds them. It used to turn the cluster path off for the whole frame. A small box (too small to
    be virtualized) stands half behind the sphere, so the second phase has something to test against the clusters."""
    scene = sphere_scene()
    box_material = tp.MeshStandardMaterial()
    box_material.color = 0x3060c0
    box = tp.Mesh(tp.BoxGeometry(0.6, 0.6, 0.6), box_material)
    box.position.set(0.9, -0.4, -0.9)
    scene.add(box)
    cam = camera(5.0)
    renderer.virtualized_geometry = True
    ready(renderer, scene, cam)
    plain = aovs(renderer, scene, cam)
    runs = renderer.virtualized_stats["runs_drawn"]
    standard_before = renderer.virtualized_stats["standard_frames"]
    assert runs >= 2
    renderer.occlusion_culling = True
    try:
        frames(renderer, scene, cam, 6)  # the visible set of the first frames settles
        culled = aovs(renderer, scene, cam)
        st = renderer.virtualized_stats
    finally:
        renderer.occlusion_culling = False
    assert st["runs_drawn"] == runs
    assert st["standard_frames"] == standard_before
    assert np.array_equal(plain["instance_ids"], culled["instance_ids"])
    assert psnr(plain["rgb"], culled["rgb"]) > 40.0


def test_a_grid_on_a_virtualized_ground_keeps_the_cluster_path_and_shows_its_lines(renderer):
    """Lines, sprites and overlay meshes are drawn against an overlay depth that is otherwise the scene drawn a second time
    from its commands, which the virtualized meshes do not have: any line in view (a GridHelper is enough) used to turn
    the cluster path off for the whole frame. On a frame that draws clusters the overlay depth is the G-buffer's, pushed
    back by what the cut may be off, so a grid lying on the ground shows. The grid's pixels: where the standard picture
    with the grid differs from it without; the picture drawn from clusters must have the grid at nearly all of them."""
    scene = sphere_scene()
    cam = camera(5.0)
    grid = tp.GridHelper(40, 40, tp.Color(0xff2020), tp.Color(0xff2020))
    grid.position.y = -1.0  # on the ground
    renderer.virtualized_geometry = False
    no_grid = aovs(renderer, scene, cam)
    scene.add(grid)
    with_grid = aovs(renderer, scene, cam)
    renderer.virtualized_geometry = True
    ready(renderer, scene, cam)
    standard_before = renderer.virtualized_stats["standard_frames"]
    clusters = aovs(renderer, scene, cam)
    st = renderer.virtualized_stats
    assert st["runs_drawn"] >= 2  # the sphere and the ground, with the grid in view
    assert st["standard_frames"] == standard_before

    def differs(a, b):
        d = np.abs(a["rgb"].reshape(H, W, 3).astype(np.int32) - b["rgb"].reshape(H, W, 3).astype(np.int32))
        return d.max(axis=2) > 24

    lines = differs(with_grid, no_grid)
    assert np.count_nonzero(lines) > 500, np.count_nonzero(lines)  # the grid is in view, as set up
    shown = np.count_nonzero(lines & differs(clusters, no_grid)) / np.count_nonzero(lines)
    assert shown > 0.9, shown


def relief(x, z):
    """A quarter of a metre of gentle relief, wavelengths of 6 to 16 m."""
    return 0.25 * (np.sin(x * 2.0 * math.pi / 12.0) * np.cos(z * 2.0 * math.pi / 15.6)
                   + 0.5 * np.sin((x + 2.0 * z) * 2.0 * math.pi / 6.6))


def test_a_small_shadow_on_a_virtualized_ground_is_as_long_as_the_standard_one(renderer):
    """The cut of the ground may sit a pixel off the triangles the shadow rays trace, which at 150 m is more than half a
    metre: of a ground with some relief the cut is the smoother surface, and a ray that starts on it starts inside the
    traced one in patches (blotches of shadow); one lifted off it by that error starts above the 4 m boxes' shadows, which
    come out thin. The shade finds the traced surface under each pixel and starts there. Pixels in shadow, clusters against
    the standard path: a lift alone had a seventh of them, no correction thirty times as many."""
    if not renderer.ray_tracing:
        pytest.skip("shadows are ray traced")
    scene = lit_scene()
    geometry = tp.PlaneGeometry(400, 400, 200, 200)  # 80 000 triangles
    p = np.array(geometry.get_attribute("position"), dtype=np.float32).reshape(-1, 3)
    p[:, 2] = relief(p[:, 0], -p[:, 1])  # the plane's local z is up once it is turned flat; its y is -z
    geometry.update_attribute("position", p)
    geometry.compute_vertex_normals()
    ground = tp.Mesh(geometry, tp.MeshStandardMaterial())
    ground.rotation.x = -math.pi / 2
    scene.add(ground)
    mat = tp.MeshStandardMaterial()
    mat.color = 0xb0b0b0
    for i in range(-4, 4):  # eight boxes 4 m tall in a row, sunk by about the relief: shadows of a few pixels
        x = 12.0 * i + 6.0
        box = tp.Mesh(tp.BoxGeometry(6, 4, 6), mat)
        box.position.set(x, float(relief(x, 0.0)) + 2.0 - 0.3, 0.0)
        scene.add(box)
    cam = tp.PerspectiveCamera(50.0, W / H, 0.1, 500.0)
    cam.position.set(0.0, 150.0, -40.0)  # from above and the -z side: the sun is on the +z side, the shadows fall toward the camera
    cam.look_at(0.0, 0.0, 0.0)
    renderer.virtualized_geometry = True
    ready(renderer, scene, cam)
    assert renderer.virtualized_stats["runs_drawn"] >= 1
    clusters = aovs(renderer, scene, cam)
    renderer.virtualized_geometry = False
    standard = aovs(renderer, scene, cam)
    renderer.virtualized_geometry = True
    ids = standard["instance_ids"].reshape(H, W)
    below = ids[int(H * 0.55):int(H * 0.8)]
    values, counts = np.unique(below[below > 0], return_counts=True)
    ground_pixels = ids == values[counts.argmax()]  # the ground: what the boxes do not cover

    def in_shadow(aov):
        lum = aov["rgb"].reshape(H, W, 3).astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722])
        on_ground = lum[ground_pixels]
        return int(np.count_nonzero(on_ground < 0.75 * np.median(on_ground)))

    a, b = in_shadow(clusters), in_shadow(standard)
    assert b > 30, (a, b)  # the standard picture has the shadows
    assert 0.85 * b <= a <= 1.2 * b, (a, b)  # not thinner (a lifted origin), not blotched (no correction)


def draped(renderer, terrain_colour, road_colour):
    """A road laid 5 cm over a terrain (a site's asphalt on its ground), two meshes cut apart, each to within a pixel of
    itself, which at 150 m is half a metre: where the terrain's cut is in front of the road's the G-buffer holds the
    terrain, though the road's triangles are above it. The terrain 200 m square with relief (80 000 triangles, 1 m quads),
    the road a 60 m strip of the same grid (24 000 triangles); one material for both when the colours are the same.
    Returns the picture and G-buffer with clusters and without, and the road's pixels (without), once it is checked that
    the terrain does show through the road (in the G-buffer) as set up."""
    scene = lit_scene()
    ground = tp.PlaneGeometry(200, 200, 200, 200)
    p = np.array(ground.get_attribute("position"), dtype=np.float32).reshape(-1, 3)
    p[:, 2] = relief(p[:, 0], -p[:, 1])
    ground.update_attribute("position", p)
    ground.compute_vertex_normals()
    under = tp.MeshStandardMaterial()
    under.color = terrain_colour
    over = under
    if road_colour != terrain_colour:
        over = tp.MeshStandardMaterial()
        over.color = road_colour
    terrain = tp.Mesh(ground, under)
    terrain.rotation.x = -math.pi / 2
    scene.add(terrain)
    strip = tp.PlaneGeometry(60, 200, 60, 200)
    q = np.array(strip.get_attribute("position"), dtype=np.float32).reshape(-1, 3)
    q[:, 2] = relief(q[:, 0], -q[:, 1]) + 0.05
    strip.update_attribute("position", q)
    strip.compute_vertex_normals()
    road = tp.Mesh(strip, over)
    road.rotation.x = -math.pi / 2
    scene.add(road)
    cam = tp.PerspectiveCamera(50.0, W / H, 0.1, 500.0)
    cam.position.set(0.0, 150.0, -40.0)
    cam.look_at(0.0, 0.0, 0.0)
    renderer.virtualized_geometry = True
    ready(renderer, scene, cam)
    assert renderer.virtualized_stats["runs_drawn"] >= 2  # both meshes are drawn from clusters
    clusters = aovs(renderer, scene, cam)
    renderer.virtualized_geometry = False
    standard = aovs(renderer, scene, cam)
    renderer.virtualized_geometry = True
    ids = standard["instance_ids"].reshape(H, W)
    middle = ids[H // 2:, W // 2 - 3:W // 2 + 3]  # the road runs through the middle of the picture
    values, counts = np.unique(middle[middle > 0], return_counts=True)
    road_pixels = ids == values[counts.argmax()]
    shown = clusters["instance_ids"].reshape(H, W)
    assert np.count_nonzero(road_pixels & (shown != ids) & (shown > 0)) > 100  # the terrain does show through, as set up
    return clusters, standard, road_pixels


def luminance(aov):
    return aov["rgb"].reshape(H, W, 3).astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722])


def test_a_road_laid_over_a_virtualized_terrain_is_not_shadowed_by_it_where_the_terrain_shows(renderer):
    """Where the terrain shows through the road (draped), a ray that starts on the terrain's triangles starts under the
    road's and comes back black: patches of road the size of a cluster. The rays start on the nearest solid triangles under
    the pixel, whichever mesh they belong to. One colour for both, so that only the light can tell them apart: pixels of the
    road much darker than its median, clusters against the standard path (which has none: a lifted origin has none either,
    an origin on the pixel's own mesh's triangles has some hundred)."""
    if not renderer.ray_tracing:
        pytest.skip("shadows are ray traced")
    clusters, standard, road_pixels = draped(renderer, 0x505050, 0x505050)
    reference = np.median(luminance(standard)[road_pixels])

    def dark(aov):
        return int(np.count_nonzero(luminance(aov)[road_pixels] < 0.8 * reference))

    assert dark(standard) <= 10, dark(standard)
    assert dark(clusters) <= 60, dark(clusters)  # the standard picture's own median, so a dark patch is one of the road's


def test_a_light_road_over_a_dark_terrain_keeps_its_colour_where_the_terrain_shows(renderer):
    """The same two meshes with a near-black terrain under a light road, as a car's dark headliner lies 6 cm under its roof
    in a mesh of its own (the parked cars of a site, from 40 m on). Where the terrain's cut is in front of the road's, the
    pixel drew the terrain's material, lit right: a black patch on the road. It draws the surface its ray meets first,
    the road's, material and all, where the terrain's own triangles are behind it. Pixels of the road under half the
    standard path's median: none to speak of (some hundred before)."""
    if not renderer.ray_tracing:
        pytest.skip("the surface is found by a ray")
    clusters, standard, road_pixels = draped(renderer, 0x202020, 0xb0b0b0)
    reference = np.median(luminance(standard)[road_pixels])

    def dark(aov):
        return int(np.count_nonzero(luminance(aov)[road_pixels] < 0.5 * reference))

    assert dark(standard) <= 10, dark(standard)
    assert dark(clusters) <= 40, dark(clusters)


def test_close_up_a_virtualized_surface_gets_the_standard_paths_indirect_light(renderer):
    """The rays of a cluster pixel start at least 2 mm toward the eye of the depth buffer's point. Seen so close that a
    pixel is under a millimetre, the geometric normal taken from the depth neighbours around THAT point came out
    sideways, and the indirect rays launched off it went into the surface: hard-edged dark patches. A tile with
    millimetre relief seen from 5 cm, lit by a uniform sky alone, with a black sheet 7 mm under it that such a ray
    meets: a fifth of the pixels came out more than a tenth darker than the standard path's, now none."""
    if not renderer.ray_tracing:
        pytest.skip("the indirect light is ray traced")
    scene = tp.Scene()
    sky = tp.float_texture(np.full((16, 32, 3), 0.15, np.float32))
    scene.environment = sky
    scene.background = sky
    geometry = tp.PlaneGeometry(0.4, 0.4, 160, 160)  # 51 200 triangles
    p = np.array(geometry.get_attribute("position"), dtype=np.float32).reshape(-1, 3)
    p[:, 2] = 0.006 * np.sin(p[:, 0] * 2.0 * math.pi / 0.05) * np.sin(p[:, 1] * 2.0 * math.pi / 0.065)
    geometry.update_attribute("position", p)
    geometry.compute_vertex_normals()
    scene.add(tp.Mesh(geometry, tp.MeshStandardMaterial()))
    black = tp.MeshStandardMaterial()
    black.color = 0x000000
    under = tp.Mesh(tp.PlaneGeometry(0.6, 0.6), black)
    under.position.z = -0.007
    scene.add(under)
    cam = tp.PerspectiveCamera(50.0, W / H, 0.005, 10.0)
    cam.position.set(0.0, -0.03, 0.042)
    cam.look_at(0.0, 0.0, 0.0)

    def picture():
        renderer.reset_temporal_history()
        frames(renderer, scene, cam, 48)
        return luminance({"rgb": np.asarray(renderer.read_aovs_typed(scene, cam, ["rgb"])["rgb"])})

    renderer.virtualized_geometry = True
    ready(renderer, scene, cam)
    assert renderer.virtualized_stats["runs_drawn"] >= 1
    clusters = picture()
    renderer.virtualized_geometry = False
    standard = picture()
    renderer.virtualized_geometry = True
    assert 40.0 < standard.mean() < 200.0, float(standard.mean())  # mid grey: a darkening would show
    darker = float(np.mean(clusters < 0.9 * standard))
    assert darker < 0.02, darker


def test_the_triangle_view_colours_each_drawn_triangle_and_leaves_no_trace(renderer):
    scene = sphere_scene()
    cam = camera(2.2)
    renderer.virtualized_geometry = True
    ready(renderer, scene, cam)
    assert renderer.triangle_view is False
    before = aovs(renderer, scene, cam)
    sphere = before["instance_ids"].reshape(H, W)
    sphere = sphere == sphere[H // 2, W // 2]
    renderer.triangle_view = True
    for virtualized in (True, False):  # the cluster draw and the ordinary one
        renderer.virtualized_geometry = virtualized
        albedo = np.asarray(renderer.read_aovs_typed(scene, cam, ["albedo"])["albedo"])
        colours = albedo.reshape(H, W, -1)[..., :3][sphere]
        assert len(np.unique(colours, axis=0)) > 200, virtualized  # the plain sphere is one colour
    renderer.virtualized_geometry = True
    renderer.triangle_view = False
    frames(renderer, scene, cam, 2)
    after = aovs(renderer, scene, cam)
    assert psnr(before["rgb"], after["rgb"]) > 40.0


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


def test_a_mesh_edited_every_frame_builds_no_hierarchy_and_leaves_no_cache(renderer, tmp_path):
    """A surface rewritten every frame (a marching-cubes liquid, cloth) gets no hierarchy: one built from a snapshot is
    out of date before it lands, and every such build used to leave a file in the cache. Once the surface is still, it gets
    one."""
    renderer.virtualized_geometry = True
    renderer.virtualized_cache_dir = str(tmp_path)
    try:
        scene = lit_scene()
        geometry = tp.SphereGeometry(1.0, 200, 100)  # 39 600 triangles
        rest = geometry.get_attribute("position")
        material = tp.MeshStandardMaterial()
        material.color = 0xc08040
        scene.add(tp.Mesh(geometry, material))
        cam = camera(5.0)
        before = renderer.virtualized_stats["hierarchies_built"]
        for k in range(120):  # positions rewritten every frame
            geometry.update_attribute("position", rest * (1.0 + 0.05 * math.sin(0.3 * k)))
            renderer.render(scene, cam)
        st = renderer.virtualized_stats
        assert st["hierarchies_built"] - before <= 1, st
        assert st["hierarchies_in_flight"] == 0, st
        assert st["runs_drawn"] == 0
        assert len(list(tmp_path.iterdir())) <= 1, [p.name for p in tmp_path.iterdir()]

        # and the picture is the standard path's
        renderer.virtualized_geometry = False
        standard = aovs(renderer, scene, cam)
        renderer.virtualized_geometry = True
        edited = aovs(renderer, scene, cam)
        assert renderer.virtualized_stats["runs_drawn"] == 0
        assert np.array_equal(standard["depth"], edited["depth"])
        assert np.array_equal(standard["instance_ids"], edited["instance_ids"])
        assert np.abs(standard["rgb"].astype(int) - edited["rgb"].astype(int)).max() <= 2

        # stopped: once it has been still for a while it gets its hierarchy, written to the cache
        frames(renderer, scene, cam, 40)
        renderer.wait_for_virtualization()
        frames(renderer, scene, cam, 6)
        st = renderer.virtualized_stats
        assert st["hierarchies_built"] - before >= 1, st
        assert st["runs_drawn"] >= 1, st
        assert len(list(tmp_path.iterdir())) >= 1
    finally:
        renderer.virtualized_cache_dir = ""


def test_a_mesh_that_was_still_drops_its_hierarchy_when_edited_and_gets_a_new_one_when_it_settles(renderer, tmp_path):
    renderer.virtualized_geometry = True
    renderer.virtualized_cache_dir = str(tmp_path)
    try:
        scene = lit_scene()
        geometry = tp.SphereGeometry(1.0, 200, 100)
        rest = geometry.get_attribute("position")
        material = tp.MeshStandardMaterial()
        material.color = 0xc08040
        scene.add(tp.Mesh(geometry, material))
        cam = camera(5.0)
        ready(renderer, scene, cam)  # still: its hierarchy lands and draws
        assert renderer.virtualized_stats["runs_drawn"] >= 1
        built = renderer.virtualized_stats["hierarchies_built"]
        for k in range(60):
            geometry.update_attribute("position", rest * (1.0 + 0.05 * math.sin(0.3 * k)))
            renderer.render(scene, cam)
        st = renderer.virtualized_stats
        assert st["runs_drawn"] == 0, st  # the hierarchy of the old shape is not drawn
        assert st["hierarchies_built"] == built, st  # and no new one is built while it changes
        frames(renderer, scene, cam, 40)
        renderer.wait_for_virtualization()
        frames(renderer, scene, cam, 6)
        st = renderer.virtualized_stats
        assert st["hierarchies_built"] == built + 1, st
        assert st["runs_drawn"] >= 1, st
        assert len(list(tmp_path.iterdir())) == 2  # the shape it had, and the one it has
    finally:
        renderer.virtualized_cache_dir = ""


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


def non_opaque_material(kind):
    """A material no cluster draw takes: an alpha test, a blend (transparent, opacity below 1) or a transmission."""
    if kind == "transmission":
        material = tp.MeshPhysicalMaterial()
        material.transmission = 0.8
    else:
        material = tp.MeshStandardMaterial()
        if kind == "alpha_test":
            material.alpha_test = 0.5
        else:
            material.transparent = True
            material.opacity = 0.5
    material.color = 0xc08040
    return material


def make_opaque(material, kind):
    """The edit that takes the material out of its kind, and the flag a material edit after its first render needs."""
    if kind == "transmission":
        material.transmission = 0.0
    elif kind == "alpha_test":
        material.alpha_test = 0.0
    else:
        material.transparent = False
        material.opacity = 1.0
    material.needs_update()


@pytest.mark.parametrize("how", ["edited", "replaced"])
@pytest.mark.parametrize("kind", ["alpha_test", "blend", "transmission"])
def test_a_geometry_that_only_non_opaque_meshes_draw_builds_no_hierarchy_until_a_material_turns_opaque(renderer, kind, how):
    """A mesh with an alpha test, a blend or a transmission is drawn the ordinary way, but its geometry used to get a
    hierarchy all the same: built, written to the cache and held in device memory, and never drawn. It gets none now,
    and gets one when a material of its mesh turns opaque, edited or replaced by another material object."""
    renderer.virtualized_geometry = True
    scene = lit_scene()
    material = non_opaque_material(kind)
    mesh = tp.Mesh(tp.SphereGeometry(1.0, 200, 100), material)  # 39 600 triangles
    scene.add(mesh)
    cam = camera(5.0)
    before = renderer.virtualized_stats
    ready(renderer, scene, cam)
    st = renderer.virtualized_stats
    assert st["hierarchies_built"] - before["hierarchies_built"] == 0, st
    assert st["hierarchies_in_flight"] == 0, st
    assert st["runs_drawn"] == 0, st

    if how == "edited":
        make_opaque(material, kind)
    else:
        opaque = tp.MeshStandardMaterial()
        opaque.color = 0xc08040
        mesh.set_material(opaque)
    ready(renderer, scene, cam)
    st = renderer.virtualized_stats
    assert st["hierarchies_built"] - before["hierarchies_built"] == 1, st
    assert st["runs_drawn"] == 1, st


def test_the_hierarchy_bytes_are_what_the_held_hierarchies_hold_now(renderer):
    """hierarchy_bytes (and with it the count of records with a hierarchy) only went up: a hierarchy dropped because its
    geometry was edited, or freed with its geometry, stayed in the figure."""
    renderer.virtualized_geometry = True
    scene = lit_scene()
    cam = camera(5.0)
    gc.collect()
    frames(renderer, scene, cam, 8)  # a scene without big meshes: what earlier scenes held is freed
    base = renderer.virtualized_stats["hierarchy_bytes"]

    geometry = tp.SphereGeometry(1.0, 200, 100)
    rest = geometry.get_attribute("position")
    material = tp.MeshStandardMaterial()
    material.color = 0xc08040
    mesh = tp.Mesh(geometry, material)
    scene.add(mesh)
    ready(renderer, scene, cam)
    held = renderer.virtualized_stats["hierarchy_bytes"]
    assert held > base, (base, held)

    geometry.update_attribute("position", rest * 1.05)  # the hierarchy of the old shape is dropped
    frames(renderer, scene, cam, 3)
    assert renderer.virtualized_stats["hierarchy_bytes"] == base

    frames(renderer, scene, cam, 40)  # still for long enough: it gets a new one
    renderer.wait_for_virtualization()
    frames(renderer, scene, cam, 6)
    assert renderer.virtualized_stats["hierarchy_bytes"] > base

    scene.remove(mesh)
    del mesh, geometry, rest, material
    gc.collect()
    frames(renderer, scene, cam, 8)  # the geometry is gone: so is its record, and its hierarchy with it
    assert renderer.virtualized_stats["hierarchy_bytes"] == base
