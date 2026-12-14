"""threepp.rl.raycast / .perception — the BVH terrain query and the camera that limits it.

Needs Warp and torch, and the tests on `step_world` a CUDA device; no PhysX and no renderer, since
the BVH is built from plain threepp meshes. Skips cleanly everywhere else.
"""

import numpy as np
import pytest
import threepp as tp

torch = pytest.importorskip("torch")
pytest.importorskip("warp")

from threepp.rl.raycast import CollectedWorld, TerrainRays, object_soup   # noqa: E402
from threepp.rl.perception import PerceivedScan                          # noqa: E402


@pytest.fixture(scope="module")
def step_world():
    """Flat ground at z=0 with a 0.5 m riser occupying x in [2.0, 2.3]."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    g = tp.Mesh(tp.BoxGeometry(40, 40, 1.0), tp.MeshStandardMaterial())
    g.position.set(0, 0, -0.5)
    w = tp.Mesh(tp.BoxGeometry(0.3, 6, 0.5), tp.MeshStandardMaterial())
    w.position.set(2.15, 0, 0.25)
    return TerrainRays(*object_soup([g, w]), up="z")


def test_heights_match_the_geometry(step_world):
    x = torch.tensor([[0.0, 2.15, 5.0, 100.0]], device="cuda")
    y = torch.zeros_like(x)
    h = step_world.heights(x, y)[0].tolist()
    assert h[0] == pytest.approx(0.0, abs=1e-4)
    assert h[1] == pytest.approx(0.5, abs=1e-4)
    assert h[2] == pytest.approx(0.0, abs=1e-4)
    assert h[3] == pytest.approx(step_world.miss)          # off the terrain entirely


def test_heights_results_do_not_alias(step_world):
    """Two live results must be two tensors.

    heights() used to hand back a view of one reused buffer, so the very common
    `h_here = heights(x, y)` followed by `heights(px, py)` silently repointed h_here at the
    second call's output. Every caller that holds one height while asking for another was
    reading the wrong numbers, and nothing in the shapes or the finiteness gave it away.

    The big query goes FIRST on purpose. A grow-on-demand buffer reallocates when the second
    call is larger, which hands the first result a private allocation and hides the bug —
    exactly why the env only produced garbage from its second control step onward.
    """
    wide = torch.zeros((1, 64), device="cuda")
    step_world.heights(wide, torch.zeros_like(wide))       # size any internal buffer to 64

    x1 = torch.tensor([[2.15]], device="cuda")             # on the riser -> 0.5
    h1 = step_world.heights(x1, torch.zeros_like(x1))
    assert h1.item() == pytest.approx(0.5, abs=1e-4)

    h2 = step_world.heights(wide, torch.zeros_like(wide))  # flat ground -> 0.0, 64 of them
    assert h2.abs().max().item() == pytest.approx(0.0, abs=1e-4)
    assert h1.item() == pytest.approx(0.5, abs=1e-4), "the first result moved under us"
    assert h1.data_ptr() != h2.data_ptr()


def test_out_buffer_is_honoured(step_world):
    x = torch.tensor([[2.15, 0.0]], device="cuda")
    buf = torch.empty(2, device="cuda")
    h = step_world.heights(x, torch.zeros_like(x), out=buf)
    assert h.data_ptr() == buf.data_ptr()
    assert h[0, 0].item() == pytest.approx(0.5, abs=1e-4)
    with pytest.raises(ValueError):
        step_world.heights(x, torch.zeros_like(x), out=torch.empty(3, device="cuda"))


def test_collected_world_records_what_it_forwards():
    class FakeWorld:
        def __init__(self):
            self.got = []

        def add_static(self, mesh, extra=None):
            self.got.append(mesh)
            return "handle"

        def set_gravity(self, g):
            return g

    fake = FakeWorld()
    rec = CollectedWorld(fake)
    m = tp.Mesh(tp.BoxGeometry(1, 1, 1), tp.MeshStandardMaterial())
    assert rec.add_static(m) == "handle"                   # forwards, and returns what it returns
    assert rec.set_gravity(9.81) == 9.81                   # untouched calls pass straight through
    assert rec.meshes == [m] and fake.got == [m]
    assert rec.world is fake


def test_the_map_remembers_what_the_camera_saw(step_world):
    root = torch.tensor([[0.0, 0.0, 0.55]], device="cuda")
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device="cuda")
    x = torch.tensor([[1.5, 2.15, 2.5, 3.0]], device="cuda")
    y = torch.zeros_like(x)
    ps = PerceivedScan(step_world, 1, origin_b=torch.zeros(1, device="cuda"),
                       bounds=(-2.0, 12.0, 1.5))

    ps.read(root, quat, x, y)
    assert ps.last_known.tolist()[0] == [1, 1, 0, 0]       # shadowed cells have no answer yet

    for step in range(1, 120):                             # walk past the riser
        root[0, 0] = step * 0.05
        ps.read(root, quat, x, y)
    root[0, 0] = 0.0
    ahead, _ = ps.read(root, quat, x, y)
    assert ps.last_visible.tolist()[0] == [1, 1, 0, 0]     # still no line of sight...
    assert ps.last_known.tolist()[0] == [1, 1, 1, 1]       # ...but now remembered
    assert ahead[0, 1].item() == pytest.approx(0.5, abs=1e-3)

    ps.forget()
    ps.read(root, quat, x, y)
    assert ps.last_known.tolist()[0] == [1, 1, 0, 0]       # a teleport drops the memory


def test_unknown_cells_read_as_flat(step_world):
    """Never-observed terrain must read as level ground, the way the deploy map does — not as a
    hole, and not as the truth the training env happens to have on hand."""
    root = torch.tensor([[0.0, 0.0, 0.55]], device="cuda")
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device="cuda")
    x = torch.tensor([[2.5]], device="cuda")               # in the riser's shadow, height 0.0
    y = torch.zeros_like(x)
    ps = PerceivedScan(step_world, 1, origin_b=torch.zeros(1, device="cuda"),
                       bounds=(-2.0, 12.0, 1.5))
    ahead, _ = ps.read(root, quat, x, y)
    assert ps.last_known.item() == 0
    assert ahead.item() == 0.0


def _at(rays, *points):
    """Heights under (a, b) points, on the CPU."""
    p = torch.tensor(points, dtype=torch.float32)
    return rays.heights(p[:, 0], p[:, 1]).tolist()


def test_refit_follows_terrain_out_of_its_first_heights():
    verts = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    rays = TerrainRays(verts, faces, device="cpu")
    for dz in (3.0, -5.0):
        rays.refit(verts + np.float32([0, 0, dz]))
        assert _at(rays, (1, 2)) == pytest.approx([dz], abs=1e-5)
    p = torch.tensor([1.0])
    assert rays.heights(p, p, h0=50.0).item() == pytest.approx(-5.0, abs=1e-4)     # from higher up, to the same end
    fixed = TerrainRays(verts, faces, device="cpu", h0=1.0, far=2.0)
    fixed.refit(verts - np.float32([0, 0, 5]))
    assert _at(fixed, (1, 2)) == [fixed.miss]                                        # the caller's own span stays


def test_every_instance_is_in_the_soup():
    boxes = tp.InstancedMesh(tp.BoxGeometry(1, 1, 1), tp.MeshBasicMaterial(), 4)
    m = np.tile(np.eye(4, dtype=np.float32), (4, 1, 1))
    m[:, 0, 3], m[:, 1, 3] = [5, 10, 15, 20], [1, 2, 3, 4]
    boxes.set_matrices(m)
    boxes.set_count(3)                                                               # the fourth is not drawn
    boxes.position.set(0, 1, 0)
    rays = TerrainRays.from_objects([boxes], device="cpu", up="y")
    assert rays.n_tris == 36
    assert _at(rays, (0, 0), (5, 0), (10, 0), (15, 0), (20, 0)) == pytest.approx([-10, 2.5, 3.5, 4.5, -10], abs=1e-5)


def test_collected_world_has_the_static_height_field():
    class FakeWorld:
        def add_static_heightfield(self, heights, cell, origin, thickness, up_axis):
            return heights.shape, cell, thickness, up_axis

    field = np.array([[0, 1, 0], [np.nan, 0, 2]], np.float32)                        # rows are y (z when y is up)
    for up in ("z", "y"):
        rec = CollectedWorld(FakeWorld())
        assert rec.add_static_heightfield(field, 2.0, tp.Vector3(10, 20, 30), up_axis=up) == ((2, 3), 2.0, 0.5, up)
        rays = TerrainRays.from_objects(rec.meshes, device="cpu", up=up)
        b, base = (20, 30) if up == "z" else (30, 20)
        got = _at(rays, (12, b), (14, b + 2), (10, b + 2), (11, b + 1), (13, b + 1))
        # the middles of the two cells lie on PhysX's diagonals: 00 to 11 with z up, 01 to 10 with y up
        middles = [0.0, 1.5] if up == "z" else [0.5, 0.0]
        assert got == pytest.approx([base + h for h in (1, 2, 0, *middles)], abs=1e-4)


def test_deformable_heights_past_the_end_of_a_long_strip():
    from threepp.terrain_deform import DeformableTerrain
    strip = DeformableTerrain((0.0, 0.0), 0.5, (3000, 4), device="cpu", z0=0.25,
                              init_height=np.linspace(0.0, 1.0, 3000)[:, None])
    x = torch.tensor([[0.0, 1499.5, 1499.25, 5000.0, -3.0]])
    h = strip.heights(x, torch.full_like(x, 1.5))[0].tolist()
    assert h == pytest.approx([0.25, 1.25, 1.25 - 0.5 / 2999, 0.25, 0.25], abs=1e-4)
