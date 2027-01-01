"""Scene-graph behaviour, including the pybind11 virtual-base regression.

Mesh/Points/Line derive from Object3D virtually; writing inherited members (the
std::string `name` especially) used to corrupt the heap. These tests pin that
down — they crash the interpreter if the concrete-binding workaround regresses.
"""
import math

import pytest

import threepp as tp

LONG = "a_name_long_enough_to_force_a_heap_allocation_xxxxxxxxxxxx"

VIRTUAL_OBJECTS = {
    "Mesh": lambda: tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial()),
    "Points": lambda: tp.Points(),
    "Line": lambda: tp.Line(tp.BufferGeometry(), tp.LineBasicMaterial()),
    "LineSegments": lambda: tp.LineSegments(tp.BufferGeometry(), tp.LineBasicMaterial()),
    "InstancedMesh": lambda: tp.InstancedMesh(tp.BoxGeometry(), tp.MeshStandardMaterial(), 4),
}


@pytest.mark.parametrize("name", list(VIRTUAL_OBJECTS))
def test_virtual_base_field_writes(name):
    make = VIRTUAL_OBJECTS[name]
    for _ in range(50):  # repeat: heap corruption is intermittent
        o = make()
        o.name = LONG
        assert o.name == LONG
        o.position.x = 1.5
        assert o.position.x == 1.5
        o.visible = False
        assert o.visible is False


@pytest.mark.parametrize("name", list(VIRTUAL_OBJECTS))
def test_world_pose_getters_virtual_leaves(name):
    # get_world_quaternion / get_world_scale / matrix_world / local<->world are
    # added to BOTH binding sites; this pins the virtual-base (Mesh/Points/Line)
    # path that shadows the bind_core.cpp base bindings.
    o = VIRTUAL_OBJECTS[name]()
    o.position.set(1, 2, 3)
    o.update_matrix_world(True)
    wp = o.get_world_position()
    assert (round(wp.x, 4), round(wp.y, 4), round(wp.z, 4)) == (1, 2, 3)
    assert isinstance(o.get_world_quaternion(), tp.Quaternion)
    ws = o.get_world_scale()
    assert (round(ws.x, 4), round(ws.y, 4), round(ws.z, 4)) == (1, 1, 1)
    # matrix_world translation is the world position (column-major elements 12..14)
    e = o.matrix_world.elements()
    assert (round(e[12], 4), round(e[13], 4), round(e[14], 4)) == (1, 2, 3)
    # local <-> world round-trip through the object's frame
    loc = o.world_to_local(tp.Vector3(1, 2, 3))
    assert abs(loc.x) < 1e-4 and abs(loc.y) < 1e-4 and abs(loc.z) < 1e-4
    wl = o.local_to_world(tp.Vector3(0, 0, 0))
    assert (round(wl.x, 4), round(wl.y, 4), round(wl.z, 4)) == (1, 2, 3)
    # The mutators through the same virtual base. rotate_x turns the object's +z
    # to world -y, translate_z moves it along that, look_at turns +z to the target.
    o = VIRTUAL_OBJECTS[name]()
    o.rotate_x(math.pi / 2)
    o.translate_z(2.0)
    assert (round(o.position.x, 4), round(o.position.y, 4), round(o.position.z, 4)) == (0, -2, 0)
    o.look_at(1, -2, 0)
    o.update_matrix_world(True)
    front = o.local_to_world(tp.Vector3(0, 0, 1))
    assert (round(front.x, 4), round(front.y, 4), round(front.z, 4)) == (1, -2, 0)


def test_add_variadic_and_children():
    scene = tp.Scene()
    a = tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial())
    b = tp.Group()
    scene.add(a, b)
    assert len(scene.children) == 2
    types = {type(c).__name__ for c in scene.children}
    assert types == {"Mesh", "Group"}  # children downcast to concrete types


def test_traverse_downcasts_and_reads_fields():
    scene = tp.Scene()
    group = tp.Group()
    group.name = "grp"
    ball = tp.Mesh(tp.SphereGeometry(), tp.MeshStandardMaterial())
    ball.name = "ball"
    group.add(ball)
    scene.add(group)

    seen = []
    scene.traverse(lambda o: seen.append((type(o).__name__, o.name)))
    assert ("Mesh", "ball") in seen
    assert ("Group", "grp") in seen


def test_mesh_material_downcasts_to_concrete():
    mesh = tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial())
    assert type(mesh.material).__name__ == "MeshStandardMaterial"
    mesh.material.roughness = 0.3  # concrete attribute reachable
    assert abs(mesh.material.roughness - 0.3) < 1e-6


def test_instanced_mesh_set_matrices():
    np = pytest.importorskip("numpy")
    n = 5
    flat = np.stack([tp.Matrix4().make_translation(i, 0, 0).elements() for i in range(n)])
    rows = np.stack([np.eye(4) for _ in range(n)])
    rows[:, 0, 3] = np.arange(n)  # row-major translation column

    for arr in (flat.astype(np.float32), rows):  # (N, 16) float32, (N, 4, 4) float64
        inst = tp.InstancedMesh(tp.BoxGeometry(), tp.MeshBasicMaterial(), n)
        inst.set_matrices(arr)
        got = np.array([inst.get_matrix_at(i).elements() for i in range(n)])
        assert np.allclose(got, flat)

    with pytest.raises(ValueError):
        inst.set_matrices(np.zeros((3, 5), np.float32))
    with pytest.raises(ValueError):
        inst.set_matrices(flat, offset=1)  # 1 + 5 > 5


def test_instanced_mesh_set_colors():
    """set_colors writes a run of instance colours in one call (the pine forest
    landed each streamed cell's tones one set_color_at call each, most of its
    streamer's main-thread time). Same values as set_color_at, at an offset,
    float32 or float64; a bad shape, dtype or a run past the capacity raises.
    The time against the per-instance loop is printed."""
    np = pytest.importorskip("numpy")
    import time

    n = 6
    rng = np.random.default_rng(5)
    cols = rng.random((n, 3)).astype(np.float32)
    inst = tp.InstancedMesh(tp.BoxGeometry(), tp.MeshBasicMaterial(), n)
    inst.set_colors(cols)
    got = np.array([[c.r, c.g, c.b] for c in (inst.get_color_at(i) for i in range(n))], np.float32)
    assert np.array_equal(got, cols)

    loop = tp.InstancedMesh(tp.BoxGeometry(), tp.MeshBasicMaterial(), n)
    for i in range(n):
        loop.set_color_at(i, tp.Color(float(cols[i, 0]), float(cols[i, 1]), float(cols[i, 2])))
    assert np.array_equal(np.array([[c.r, c.g, c.b] for c in (loop.get_color_at(i) for i in range(n))],
                                   np.float32), got)

    inst.set_colors(np.ones((2, 3), np.float64), offset=4)  # float64, the last two
    got2 = np.array([[c.r, c.g, c.b] for c in (inst.get_color_at(i) for i in range(n))], np.float32)
    assert np.array_equal(got2[:4], cols[:4]) and np.array_equal(got2[4:], np.ones((2, 3), np.float32))

    with pytest.raises(ValueError):
        inst.set_colors(np.zeros((3, 4), np.float32))       # not (N, 3)
    with pytest.raises(ValueError):
        inst.set_colors(np.zeros((3, 3), np.int32))         # not float
    with pytest.raises(ValueError):
        inst.set_colors(cols, offset=1)                     # 1 + 6 > 6

    big = 20000
    many = rng.random((big, 3)).astype(np.float32)
    a = tp.InstancedMesh(tp.BoxGeometry(), tp.MeshBasicMaterial(), big)
    t0 = time.perf_counter()
    a.set_colors(many)
    bulk_ms = (time.perf_counter() - t0) * 1e3
    b = tp.InstancedMesh(tp.BoxGeometry(), tp.MeshBasicMaterial(), big)
    col = tp.Color()
    t0 = time.perf_counter()
    for i in range(big):
        col.set_rgb(float(many[i, 0]), float(many[i, 1]), float(many[i, 2]))
        b.set_color_at(i, col)
    b.instance_color_needs_update()
    loop_ms = (time.perf_counter() - t0) * 1e3
    print(f"\n{big} instance colours: set_colors {bulk_ms:.3f} ms, set_color_at loop {loop_ms:.1f} ms")
    assert bulk_ms < loop_ms


def test_skinned_mesh_is_a_mesh_with_a_skeleton():
    """SkinnedMesh/Bone/Skeleton are registered: a skinned mesh is a tp.Mesh
    (material/geometry work) and comes back as SkinnedMesh from children."""
    import numpy as np

    geom = tp.BoxGeometry(1, 1, 1)
    n = geom.get_attribute("position").shape[0]
    geom.set_attribute("skinIndex", np.zeros((n, 4), np.float32))
    weights = np.zeros((n, 4), np.float32)
    weights[:, 0] = 2.0
    geom.set_attribute("skinWeight", weights)

    bone = tp.Bone()
    bone.name = "root"
    mesh = tp.SkinnedMesh(geom, tp.MeshStandardMaterial())
    mesh.add(bone)
    mesh.bind(tp.Skeleton([bone]))

    assert isinstance(mesh, tp.Mesh)
    assert type(mesh.material).__name__ == "MeshStandardMaterial"
    assert isinstance(mesh.skeleton.bones[0], tp.Bone)
    assert mesh.skeleton.get_bone_by_name("root").name == "root"
    assert mesh.skeleton.get_bone_by_name("missing") is None
    assert len(mesh.skeleton.bone_inverses) == 1
    assert mesh.bind_mode == tp.SkinnedMeshBindMode.ATTACHED

    mesh.normalize_skin_weights()
    assert np.allclose(geom.get_attribute("skinWeight")[:, 0], 1.0)

    group = tp.Group()
    group.add(mesh)
    assert isinstance(group.children[0], tp.SkinnedMesh)


# None where an Object3D is needed. as_object3d used to turn None into an empty pointer
# that its callers dereferenced: an access violation, not an exception.
_NONE_WHERE_AN_OBJECT_IS_NEEDED = {
    "Object3D.copy": lambda: tp.Group().copy(None),
    "Object3D.remove": lambda: tp.Group().remove(None),
    "Mesh.remove": lambda: tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial()).remove(None),
    "BoxHelper": lambda: tp.BoxHelper(None),
    "BoxHelper.set_from_object": lambda: tp.BoxHelper(tp.Group()).set_from_object(None),
    "SkeletonHelper": lambda: tp.SkeletonHelper(None),
    "Box3.set_from_object": lambda: tp.Box3().set_from_object(None),
    "AnimationMixer": lambda: tp.AnimationMixer(None),
    "Raycaster.intersect_object": lambda: tp.Raycaster().intersect_object(None),
    "Raycaster.intersect_objects": lambda: tp.Raycaster().intersect_objects([None]),
}


@pytest.mark.parametrize("name", list(_NONE_WHERE_AN_OBJECT_IS_NEEDED))
def test_none_where_an_object_is_needed_raises_type_error(name):
    with pytest.raises(TypeError, match="Object3D"):
        _NONE_WHERE_AN_OBJECT_IS_NEEDED[name]()


@pytest.mark.parametrize("make", [tp.Group, lambda: tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial())],
                         ids=["Group", "Mesh"])
def test_adding_none_is_still_ignored(make):
    # Object3D::add logs a warning for a null child and ignores it; as_object3d's TypeError is
    # for the callers that would dereference it.
    parent = make()
    child = tp.Group()
    parent.add(None, child)
    assert len(parent.children) == 1


def test_a_value_of_the_wrong_type_raises_type_error():
    for wrong in (5, "x", tp.Vector3(), tp.BoxGeometry()):
        with pytest.raises(TypeError, match="Object3D"):
            tp.Group().add(wrong)
    with pytest.raises(TypeError, match="str"):
        tp.Scene().background = "red"
    with pytest.raises(TypeError, match="list"):
        tp.SceneWind([1, 2, 3])


def test_none_clears_the_background():
    scene = tp.Scene()
    scene.background = 0xFF0000
    assert scene.background.is_color()
    scene.background = None
    assert not scene.background.is_color() and not scene.background.is_texture()


def test_vectors_handed_out_by_sky_and_grass_are_live():
    sky = tp.Sky()
    sky.sun_position.set(1, 2, 3)
    sky.sun_position.y = 5
    assert sky.sun_position == tp.Vector3(1, 5, 3)
    grass = tp.GrassMesh(tp.BoxGeometry(), tp.MeshBasicMaterial())
    grass.wind_dir.set(0.5, 0.25)
    assert grass.wind_dir == tp.Vector2(0.5, 0.25)


def test_soft_mesh_hangs_falls_and_lands():
    np = pytest.importorskip("numpy")
    bar = tp.SoftMesh(tp.BoxGeometry(0.4, 0.05, 0.05, 16, 2, 2), tp.MeshBasicMaterial(), cells=8, youngs_modulus=2e4)
    assert bar.cells == 8 and bar.youngs_modulus == pytest.approx(2e4)
    hand = bar.pin(lambda p: p.x < -0.19)
    nodes = bar.nodes()
    assert nodes.shape == (bar.node_count, 3) and nodes.dtype == np.float32
    for _ in range(30):
        bar.step(1 / 60)
    bar.solve()
    assert bar.center.y < -0.005  # it sags from the held end
    bar.release(hand)
    bar.add_plane(tp.Vector3(0, -0.3, 0), tp.Vector3(0, 1, 0))
    assert bar.collider_count == 1
    for _ in range(60):
        bar.step(1 / 60)
    bar.solve()
    assert bar.center.y == pytest.approx(-0.275, abs=0.01)
    assert bar.part_count == 1 and len(bar.muscles) == 1
    assert bar.center_of(0) == bar.center
    bar.muscles[0].curvature = 2.0
    bar.gravity.set(0, 0, 0)
    assert bar.muscles[0].curvature == 2.0 and bar.gravity == tp.Vector3(0, 0, 0)
    bar.clear_colliders()
    bar.muscles[0].curvature = 0.0
    bar.place(tp.Matrix4(), velocity=tp.Vector3(2, 0, 0))
    for _ in range(30):
        bar.step(1 / 60)
    bar.solve()
    assert bar.center.x == pytest.approx(1.0, abs=0.01)
    with pytest.raises(IndexError):
        bar.set_frame(7, tp.Matrix4())


def test_soft_mesh_with_a_bone_in_it():
    pytest.importorskip("numpy")

    def sag(youngs_modulus=2e4, **kw):
        bar = tp.SoftMesh(tp.BoxGeometry(0.4, 0.05, 0.05, 16, 2, 2), tp.MeshBasicMaterial(), cells=12, youngs_modulus=youngs_modulus, iterations=8, rolling=3.0, **kw)
        assert bar.rolling == 3.0
        bar.pin(lambda p: p.x < -0.17)
        for _ in range(40):
            bar.step(1 / 60)
            bar.solve()
        return -bar.center.y

    firm = sag(firmness=lambda p: 40.0)
    assert firm == pytest.approx(sag(youngs_modulus=8e5), rel=1e-3)
    assert firm < 0.5 * sag()
    with pytest.raises(ValueError):
        sag(firmness=lambda p: 0.0)


def test_soft_mesh_is_cut():
    pytest.importorskip("numpy")
    crumb = tp.MeshStandardMaterial()
    loaf = tp.SoftMesh(tp.BoxGeometry(0.12, 0.06, 0.06), tp.MeshStandardMaterial(), cells=12, max_substep=1 / 960,
                       inside=crumb, inside_uv=lambda p: tp.Vector2(p.z, p.y), friction=0.4)
    assert loaf.inside.material == crumb
    loaf.gravity.set(0, 0, 0)
    whole = loaf.volume(0)
    assert whole == pytest.approx(0.12 * 0.06 * 0.06, rel=1e-3)

    def at(y):
        return tp.Matrix4().make_translation(0.01, y, 0)

    knife = loaf.add_frame(at(0.05))
    loaf.add_blade(tp.Vector3(0, 0, -0.05), tp.Vector3(0, 0, 0.05), tp.Vector3(0, 1, 0), height=0.1, frame=knife)
    assert loaf.blade_count == 1
    for i in range(30):
        loaf.set_frame(knife, at(0.05 - 0.003 * i))
        loaf.step(1 / 60)
        loaf.solve()
    assert loaf.part_count == 2
    halves = sorted(loaf.volume(p) for p in range(2))
    assert halves[0] == pytest.approx(0.05 * 0.06 * 0.06, rel=0.05)
    assert sum(halves) == pytest.approx(whole, rel=1e-5)
    loaf.clear_blades()
    assert loaf.blade_count == 0

    plain = tp.SoftMesh(tp.BoxGeometry(0.12, 0.06, 0.06), tp.MeshStandardMaterial(), cells=12)
    assert plain.inside is None  # only a body with an inside can be cut


def test_river_runs_down_its_bed():
    np = pytest.importorskip("numpy")

    def bed(x, z):  # a channel 2 m wide that falls 2 % along z
        return -0.02 * z + 0.5 * np.maximum(np.abs(x) - 1.0, 0.0)

    kw = dict(x0=-3, z0=0, width=6, length=20, cell_size=0.25, inflows=[(-1, 0.6, 1, 1.4, 0.5)], outflows=[(-3, 18.5, 3, 20)])
    river = tp.River(bed, **kw)
    assert river.inflow(0) == pytest.approx(0.5) and river.cell_count > 0 and river.volume == 0
    river.settle(60)
    river.solve()
    w = river.at(0, 10)
    assert w.depth > 0.1 and w.velocity.z > 0.3 and w.level == pytest.approx(-0.2 + w.depth, abs=0.02)
    # what goes through a section is what comes in
    x = np.arange(-3, 3, 0.125) + 0.0625
    s = river.sample(np.stack([x, np.full_like(x, 10)], axis=1))
    assert s.shape == (len(x), 6) and s.dtype == np.float32
    assert (s[:, 0] * s[:, 4]).sum() * 0.125 == pytest.approx(0.5, rel=0.08)
    assert river.landings().shape[1] == 7

    # the same bed as an array finds the same water
    x, z = np.meshgrid(-3 + 0.25 * (np.arange(24) + 0.5), 0.25 * (np.arange(80) + 0.5))
    twin = tp.River(bed(x, z), **kw)
    twin.settle(60)
    twin.solve()
    assert twin.at(0, 10).depth == pytest.approx(w.depth, abs=1e-3)

    with pytest.raises(ValueError, match="shape of x"):
        tp.River(lambda x, z: 1.0, **kw)
    with pytest.raises(ValueError, match="rows along z"):
        tp.River(np.zeros(5), **kw)
    with pytest.raises(IndexError):
        river.set_gate(0, 0.1)


def test_river_gate_and_reach():
    np = pytest.importorskip("numpy")
    river = tp.River(0.0, 0, 0, 4, 8, cell_size=0.25, level=lambda x, z: np.where(z < 4, 1.0, -1.0), reach=lambda x, z: np.abs(x - 2) < 1.5,
                     gates=[(0, 4, 4, 4, 0.0)])
    river.settle(5)
    river.solve()
    assert river.at(2, 6).depth == 0 and river.at(2, 2).depth == pytest.approx(1.0, abs=1e-3) and river.gate_flow(0) == 0
    river.set_gate(0, 0.2)
    river.settle(5)
    river.solve()
    assert river.at(2, 6).depth > 0.05 and river.gate(0) == pytest.approx(0.2)
    assert isinstance(river.material, tp.MeshPhysicalMaterial)
    assert isinstance(tp.River.stream_material(tp.Color(0.6, 0.4, 0.2), 0.5), tp.MeshPhysicalMaterial)


def test_instances_past_the_capacity_raise():
    np = pytest.importorskip("numpy")
    inst = tp.InstancedMesh(tp.BoxGeometry(), tp.MeshBasicMaterial(), 4)
    with pytest.raises(ValueError, match="capacity 4"):
        inst.set_count(5)
    inst.set_count(4)
    assert inst.count == 4
    for offset in (3, 5, 2**64 - 1):  # the last one plus 2 wraps round to 1
        with pytest.raises(ValueError):
            inst.set_matrices(np.zeros((2, 4, 4)), offset=offset)
        with pytest.raises(ValueError):
            inst.set_colors(np.zeros((2, 3)), offset=offset)
        with pytest.raises(ValueError):
            inst.set_fades(np.zeros(2), offset=offset)


def test_a_scene_holds_its_height_fog():
    """None until one is assigned; its fields can be set in place, on the scene's own."""
    scene = tp.Scene()
    assert scene.height_fog is None
    layer = tp.HeightFog(density=0.01, base_y=2.0, falloff=30.0, top_noise=9.0)
    scene.height_fog = layer
    assert scene.height_fog == layer
    scene.height_fog.density = 0.02
    assert scene.height_fog.density == pytest.approx(0.02)
    assert layer.density == pytest.approx(0.01)
    scene.height_fog = None
    assert scene.height_fog is None
