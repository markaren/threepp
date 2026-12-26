"""threepp.vision.labels: boxes from an id image are exact (x1/y1 exclusive, id 0 skipped,
class by majority, min_pixels), the YOLO and COCO writers produce the documented numbers,
DatasetWriter lays out an Ultralytics dataset, and boxes read from a rendered box and sphere
agree with their analytic projection to within 1 px, on either renderer."""
import json

import numpy as np
import pytest

import threepp as tp
from threepp.vision import labels as L
from threepp.vision import targets as T


def _ids():
    ids = np.zeros((40, 60), np.uint32)
    cls = np.zeros_like(ids)
    ids[5:15, 10:30] = 7       # 10 x 20 block, rows 5..14, cols 10..29
    cls[5:15, 10:30] = 2
    ids[20:21, 50:51] = 9      # a single pixel
    cls[20, 50] = 3
    ids[30:38, 0:4] = 1        # touching the left edge
    cls[30:38, 0:4] = 1
    cls[30, 0] = 5             # one stray class pixel: majority still wins
    return ids, cls


def test_instance_boxes_exact():
    ids, cls = _ids()
    boxes = L.instance_boxes(ids, cls)
    assert [b.id for b in boxes] == [1, 7, 9]
    b1, b7, b9 = boxes
    assert (b7.x0, b7.y0, b7.x1, b7.y1, b7.pixels, b7.cls) == (10, 5, 30, 15, 200, 2)
    assert (b9.x0, b9.y0, b9.x1, b9.y1, b9.w, b9.h) == (50, 20, 51, 21, 1, 1)
    assert (b1.x0, b1.x1, b1.cls) == (0, 4, 1)
    assert [b.id for b in L.instance_boxes(ids, cls, min_pixels=2)] == [1, 7]
    assert all(b.cls == 0 for b in L.instance_boxes(ids))
    assert L.instance_boxes(np.zeros((4, 4), np.uint32)) == []


def test_boxes_know_the_size_of_their_id_image(tmp_path):
    # Ids at the Vulkan renderer's default scale of 0.67 beside a full-size picture:
    # an object over columns 600..799 and rows 300..449 of 960 x 540.
    W, H = 960, 540
    w, h = int(W * 0.67), int(H * 0.67)
    xs, ys = (np.arange(w) + 0.5) / w * W, (np.arange(h) + 0.5) / h * H
    ids = np.zeros((h, w), np.uint32)
    ids[((ys >= 300) & (ys < 450))[:, None] & ((xs >= 600) & (xs < 800))[None, :]] = 7
    cls = (ids > 0).astype(np.uint32)
    b, = L.instance_boxes(ids, cls)
    assert b.image_size == (w, h)

    rows, cols = np.nonzero(L.draw_boxes(np.zeros((H, W, 3), np.uint8), [b]).any(axis=2))
    drawn = np.array([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
    assert np.abs(drawn - (600, 300, 800, 450)).max() <= 1

    with pytest.raises(ValueError, match="render_scale = 1.0"):
        L.write_coco(tmp_path / "c.json", [{"file_name": "a.png", "width": W, "height": H, "boxes": [b]}], {1: "x"})
    with pytest.raises(ValueError, match="render_scale = 1.0"):
        L.write_yolo(tmp_path / "a.txt", [b], W, H)

    # The writer divides by the ids' own size, which is right at any scale.
    L.DatasetWriter(tmp_path / "ds", {1: "x"}).add(np.zeros((H, W, 3), np.uint8), ids, cls)
    line = (tmp_path / "ds/labels/train/000000.txt").read_text().split()
    assert np.allclose([float(v) for v in line[1:]], [700 / W, 375 / H, 200 / W, 150 / H], atol=1.0 / h)

    by_hand = L.Box(1, 1, 0, 0, 10, 10, 100)
    assert by_hand.yolo(100, 100) == (0.05, 0.05, 0.1, 0.1)


def test_masks():
    ids, _ = _ids()
    m = L.masks(ids)
    assert sorted(m) == [1, 7, 9] and m[7].sum() == 200 and m[7].dtype == bool


def test_yolo_and_coco(tmp_path):
    ids, cls = _ids()
    boxes = L.instance_boxes(ids, cls)
    lines = L.yolo_lines(boxes, 60, 40, class_map={2: 0, 3: 1})
    assert lines == ["0 0.333333 0.250000 0.333333 0.250000",
                     "1 0.841667 0.512500 0.016667 0.025000"]
    p = L.write_yolo(tmp_path / "l" / "a.txt", boxes, 60, 40, {2: 0})
    assert p.read_text() == lines[0] + "\n"
    c = L.write_coco(tmp_path / "coco.json",
                     [{"file_name": "a.png", "width": 60, "height": 40, "boxes": boxes}],
                     {1: "edge", 2: "block"})
    doc = json.loads(c.read_text())
    assert [a["bbox"] for a in doc["annotations"]] == [[0, 30, 4, 8], [10, 5, 20, 10]]
    assert [a["area"] for a in doc["annotations"]] == [32, 200]
    assert all(a["iscrowd"] == 0 and a["image_id"] == 1 for a in doc["annotations"])
    assert doc["categories"] == [{"id": 1, "name": "edge"}, {"id": 2, "name": "block"}]


def test_dataset_writer(tmp_path):
    ids, cls = _ids()
    rgb = np.zeros((40, 60, 3), np.uint8)
    w = L.DatasetWriter(tmp_path / "ds", {2: "block", 1: "edge"}, val_every=2, min_pixels=1)
    w.add(rgb, ids, cls)
    w.add(rgb, ids, cls)
    root = tmp_path / "ds"
    assert (root / "images/train/000000.png").exists() and (root / "images/val/000001.png").exists()
    assert (root / "classes.txt").read_text().split() == ["edge", "block"]
    y = (root / "dataset.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in y and "val: images/val" in y and '  1: "block"' in y
    lab = (root / "labels/train/000000.txt").read_text().split("\n")
    assert lab[0].startswith("0 ") and lab[1].startswith("1 ")  # edge -> 0, block -> 1


def test_dataset_names_stay_names(tmp_path):
    """Names that YAML would read as something else, or that the system's code page lacks."""
    names = ["båt", "no", "007", "sign: stop", "\u8239"]
    L.DatasetWriter(tmp_path / "ds", dict(enumerate(names)))
    y = (tmp_path / "ds" / "dataset.yaml").read_text(encoding="utf-8")
    read = [json.loads(line.split(": ", 1)[1]) for line in y.split("names:\n")[1].splitlines()]     # (quoted as in JSON)
    assert read == names
    assert (tmp_path / "ds" / "classes.txt").read_text(encoding="utf-8").splitlines() == names


def test_dataset_rerun_never_mixes_the_splits(tmp_path):
    ids, cls = _ids()
    rgb = np.zeros((40, 60, 3), np.uint8)

    def run(val_every, frames):
        w = L.DatasetWriter(tmp_path / "ds", {1: "edge", 2: "block"}, val_every=val_every)
        for _ in range(frames):
            w.add(rgb, ids, cls)
    run(2, 4)
    run(2, 5)                                                   # the same split: written over
    with pytest.raises(ValueError, match="000001.png in 'val'"):
        run(3, 4)
    pictures = {s: {p.name for p in (tmp_path / "ds/images" / s).iterdir()} for s in ("train", "val")}
    assert len(pictures["train"]) == 3 and len(pictures["val"]) == 2 and not pictures["train"] & pictures["val"]


# --------------------------------------------------------------------------- #
# Rendered
# --------------------------------------------------------------------------- #

W, H = 640, 480


@pytest.fixture(scope="module", params=["gl", "vulkan"])
def renderer(request):
    if request.param == "vulkan" and not tp.HAS_VULKAN:
        pytest.skip("built without the Vulkan backend")
    canvas = tp.Canvas("vision-labels", width=W, height=H, headless=True, vsync=False)
    renderer = (tp.VulkanRenderer if request.param == "vulkan" else tp.GLRenderer)(canvas)
    if request.param == "vulkan":
        renderer.render_scale = 1.0
    yield renderer


def labelled_scene():
    """A box, a sphere and a torus in front of a known camera at the origin."""
    scene = tp.Scene()
    scene.background = 0x303840
    scene.add(tp.HemisphereLight(0xffffff, 0x404048, 1.0))
    sun = tp.DirectionalLight(0xffffff, 2.0)
    sun.position.set(2, 5, 3)
    scene.add(sun)
    cam = tp.PerspectiveCamera(50, W / H, 0.05, 100)
    cam.film_gauge = 6.3
    cam.set_focal_length(4.8)
    cam.update_projection_matrix()
    scene.add(cam)
    objs = []
    for k, (geo, pos, col, c) in enumerate([
            (tp.BoxGeometry(0.6, 0.4, 0.5), (-0.7, 0.2, -3.0), 0xdd4444, 1),
            (tp.SphereGeometry(0.35, 96, 48), (0.5, -0.3, -2.5), 0x44dd55, 2),
            (tp.TorusGeometry(0.3, 0.1, 24, 48), (0.9, 0.6, -3.5), 0x4477ee, 2)]):
        m = tp.MeshStandardMaterial()
        m.color = col
        mesh = tp.Mesh(geo, m)
        mesh.position.set(*pos)
        if k == 0:
            mesh.rotation.set(0.3, 0.5, 0.0)
        scene.add(mesh)
        objs.append((mesh, c))
    return scene, cam, objs


def _analytic_box(cam, K, pts_local, mesh):
    Mw = np.asarray(mesh.matrix_world.to_numpy(), np.float64)
    C = np.asarray(cam.matrix_world.to_numpy(), np.float64)
    P = (np.linalg.inv(C) @ Mw @ np.c_[pts_local, np.ones(len(pts_local))].T).T
    # threepp camera: -z forward, +y up. The engine's cx/cy put pixel CENTRES on integers
    # (OpenCV); the boxes count from the pixel EDGE (x1/y1 exclusive), half a pixel up-left of
    # that, so u, v here are shifted by 0.5 into pixel-edge coordinates.
    u = K["cx"] + 0.5 + K["fx"] * P[:, 0] / -P[:, 2]
    v = K["cy"] + 0.5 - K["fy"] * P[:, 1] / -P[:, 2]
    return u.min(), v.min(), u.max(), v.max()


def test_rendered_boxes_match_projection(renderer):
    scene, cam, objs = labelled_scene()
    for i, (mesh, c) in enumerate(objs):
        renderer.set_instance_id(mesh, 10 + i)
        renderer.set_class_id(mesh, c)
    out = renderer.read_aovs_typed(scene, cam, ["rgb", "instance_ids"])
    ids = out["instance_ids"]
    assert out["rgb"].shape == (H, W, 3) and ids.shape == (H, W) and ids.dtype == np.uint32
    cls = renderer.read_class_ids(scene, cam)
    K = renderer.camera_intrinsics
    boxes = {b.id: b for b in L.instance_boxes(ids, cls)}
    assert sorted(boxes) == [10, 11, 12]
    assert [boxes[i].cls for i in (10, 11, 12)] == [1, 2, 2]
    # box: its 8 corners; sphere: a dense sample of its surface (the silhouette's
    # extremes are surface points)
    corners = np.array([[x, y, z] for x in (-0.3, 0.3) for y in (-0.2, 0.2) for z in (-0.25, 0.25)])
    th, ph = np.meshgrid(np.linspace(0, np.pi, 400), np.linspace(0, 2 * np.pi, 800))
    sphere = 0.35 * np.c_[(np.sin(th) * np.cos(ph)).ravel(), np.cos(th).ravel(), (np.sin(th) * np.sin(ph)).ravel()]
    for iid, pts in ((10, corners), (11, sphere)):
        u0, v0, u1, v1 = _analytic_box(cam, K, pts, objs[iid - 10][0])
        b = boxes[iid]
        err = np.array([b.x0 - u0, b.y0 - v0, b.x1 - u1, b.y1 - v1])
        assert np.abs(err).max() <= 1.0, (iid, err)


def test_an_automatic_id_is_none_that_was_pinned(renderer):
    scene, cam, objs = labelled_scene()
    renderer.set_instance_id(objs[0][0], 1)
    renderer.set_instance_id(objs[1][0], 2)
    ids = np.unique(renderer.read_instance_ids(scene, cam))
    assert len(ids) == 4, ids                 # the background and three objects
    assert {0, 1, 2} < set(ids.tolist())


def test_gl_labels_at_a_size_of_their_own():
    canvas = tp.Canvas("vision-labels-size", width=64, height=48, headless=True, vsync=False)
    gl = tp.GLRenderer(canvas)
    scene, cam, objs = labelled_scene()
    ids = gl.read_instance_ids(scene, cam, 320, 240)
    assert ids.shape == (240, 320)
    # Ids of their own: one each, the same the next time.
    assert len(np.unique(ids)) == 4
    assert (gl.read_instance_ids(scene, cam, 320, 240) == ids).all()
    assert gl.read_instance_ids(scene, cam).shape == (48, 64)
    with pytest.raises(ValueError, match="instance_ids"):
        gl.read_aovs_typed(scene, cam, ["depth"])
