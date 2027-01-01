"""threepp.clay: what it takes, from where it looks, what the colours and the report say, and its window's loop without one."""
import base64
import json
import math

import numpy as np
import pytest

import threepp as tp
from threepp import clay, sdf
from threepp.capture import read_png

SMALL = (160, 120)


def on(picture):
    """Where there is clay in a picture: it is warm, and all round it is bluish."""
    p = picture.astype(int)
    return p[..., 0] > p[..., 2] + 4


def middle(picture):
    y, x = np.nonzero(on(picture))
    return (x.min() + x.max() + 1) / 2 / picture.shape[1], (y.min() + y.max() + 1) / 2 / picture.shape[0]


def quaternion(axis, angle):
    return (*(math.sin(angle / 2) * np.array(axis)), math.cos(angle / 2))


@pytest.fixture
def post():
    """A post two high that gives in the middle fifth: below it follows one bone, above it the other."""
    geometry = tp.CylinderGeometry(.15, .15, 2, 24, 60)
    points = geometry.get_attribute("position") + np.float32([0, 1, 0])
    geometry.set_attribute("position", points)
    upper = np.clip((points[:, 1] - .8) / .4, 0, 1)
    low, top = tp.Bone(), tp.Bone()
    low.name, top.name = "low", "top"
    top.position.y = 1
    low.add(top)
    mesh = tp.SkinnedMesh(geometry, tp.MeshStandardMaterial())
    mesh.add(low)
    mesh.update_matrix_world(True)
    mesh.bind(tp.Skeleton([low, top]))
    tp.set_skin_weights(geometry, np.stack([1 - upper, upper], 1))
    return mesh, top


def test_it_is_all_in_the_picture_from_every_side():
    view = clay.Clay(tp.BoxGeometry(1, 2, 5))
    for name, picture in view.pictures(list(clay.DIRECTIONS), size=SMALL).items():
        seen = on(picture)
        assert picture.shape == (120, 160, 3)
        assert seen.sum() > 400, name
        assert not (seen[0].any() or seen[-1].any() or seen[:, 0].any() or seen[:, -1].any()), name
        np.testing.assert_allclose(middle(picture), (.5, .5), atol=.05)


def test_which_side_is_which():
    parts = tp.Group()
    for at, size in (((0, 0, 0), .5), ((1.5, 0, 0), .2), ((0, 0, 1.5), .2)):  # something on its left and something in front
        box = tp.Mesh(tp.BoxGeometry(size, size, size), tp.MeshStandardMaterial())
        box.position.set(*at)
        parts.add(box)
    shots = clay.Clay(parts).pictures(["front", "side", "top"], size=SMALL)
    big = {v: np.argmax(on(p).sum(0)) / 160 for (v, _), p in shots.items()}
    assert big["front"] < .45  # its left is to the right
    assert big["side"] > .55  # it looks to the left
    assert np.argmax(on(shots["top", None]).sum(1)) / 120 > .55  # and up, from above


def test_the_same_places_whatever_it_is_measured_in_and_wherever_it_goes(post):
    mesh, _ = post
    still = clay.Clay(mesh).pictures(["quarter"], size=SMALL)["quarter", None]

    def away(t):
        mesh.position.set(40 * t, 0, 7 * t)
        mesh.quaternion.set(*quaternion((0, 1, 0), 2 * t))

    box = tp.BoxGeometry(.3, 2, .1)
    for thing, pose in ((mesh, away), (box, None)):
        if pose is None:
            still = clay.Clay(box).pictures(["quarter"], size=SMALL)["quarter", None]
            points = box.get_attribute("position") * np.float32(1000)
            moved = clay.Clay((points, box.get_index())).pictures(["quarter"], size=SMALL)
        else:
            moved = clay.Clay(thing, pose).pictures(["quarter"], [1.0], size=SMALL)
        for picture in moved.values():
            assert (on(picture) != on(still)).mean() < .004


def test_two_versions_can_be_seen_from_exactly_the_same_places():
    a, b = clay.Clay(tp.BoxGeometry(1, 1, 1)), clay.Clay(tp.BoxGeometry(1, .5, 1))
    first = a.pictures(["front"], size=SMALL)["front", None]
    second = b.pictures(["front"], size=SMALL, like=a)["front", None]
    wide = [np.ptp(np.nonzero(on(p).any(0))[0]) for p in (first, second)]
    assert abs(wide[0] - wide[1]) <= 2


def test_one_looks_at_a_bone_a_part_or_the_head(post):
    mesh, _ = post
    view = clay.Clay(mesh)
    assert view.points[view.region("top"), 1].min() > .95
    near = view.pictures(["side:top"], size=SMALL)["side:top", None]
    far = view.pictures(["side"], size=SMALL)["side", None]
    assert on(near).sum() > 1.5 * on(far).sum()
    assert view.points[view.region("head"), 1].min() > 1.5  # no bone of that name: what is highest
    assert view.points[view.region("feet"), 1].max() < .3
    with pytest.raises(ValueError, match="no 'tail' to look at; there are low, top"):
        view.pictures(["side:tail"], size=SMALL)
    with pytest.raises(ValueError, match="no view 'middle'; there are front"):
        view.pictures(["middle"], size=SMALL)


@pytest.mark.parametrize("by, long, short", [(.4, 2, 1), (-.2, 1, .5)])
def test_how_far_the_skin_is_drawn_and_pressed(post, by, long, short):
    mesh, top = post
    mesh.scale.set(100, 100, 100)  # which draws nothing out
    view = clay.Clay(mesh, lambda t: setattr(top.position, "y", 1 + by * t))
    side = np.abs(np.hypot(view.points[:, 0], view.points[:, 2]) - 15) < .1
    height = view.points[:, 1] / 100
    gives, stays = side & (np.abs(height - 1) < .15), side & (np.abs(height - 1) > .25)
    for t, most, least in ((0, 1, 1), (1, long, short)):
        drawn, pressed, through = view.strain(t)
        np.testing.assert_allclose(drawn[gives], most, atol=.02)
        np.testing.assert_allclose(pressed[gives], least, atol=.02)
        np.testing.assert_allclose(drawn[stays], 1, atol=.02)
        np.testing.assert_allclose(pressed[stays], 1, atol=.02)
        assert not through.any()
    lines = view.report([0, 1]).splitlines()
    assert lines[1] == "0.00 s: nothing"
    assert ("drawn out up to 2.0 x" if by > 0 else "pressed down to 0.50 x") in lines[2]
    assert "low" in lines[2] and "through" not in lines[2]


def test_where_it_goes_through_itself(post):
    mesh, top = post
    view = clay.Clay(mesh, lambda t: top.quaternion.set(*quaternion((0, 0, 1), math.radians(120) * t)))
    _, _, through = view.strain(1)
    assert through.any() and (np.abs(view.points[through, 1] - 1) < .5).all()
    assert "through itself" in view.report([1])

    # What went through something from the start is as it was made.
    both = tp.Group()
    for at in (0, .4):
        ball = tp.Mesh(tp.SphereGeometry(.5), tp.MeshStandardMaterial())
        ball.position.x = at
        both.add(ball)
    view = clay.Clay(both, lambda t: ball.position.set(.4 + t, 0, 0))
    drawn, _, through = view.strain(0)
    assert not through.any()
    np.testing.assert_allclose(drawn, 1, atol=1e-3)


def test_what_hangs_on_a_bone_goes_with_the_skin_and_is_not_drawn_out(post):
    mesh, top = post
    hat = tp.Mesh(tp.ConeGeometry(.3, .3), tp.MeshStandardMaterial())
    hat.scale.set(2, 2, 2)
    hat.position.y = 1
    top.add(hat)
    view = clay.Clay(mesh, lambda t: setattr(top.position, "y", 1 + t))
    its = np.arange(len(view.points)) >= len(mesh.geometry.get_attribute("position"))
    high = view.moment(0).points[its, 1].max()
    drawn, pressed, _ = view.strain(.2)
    np.testing.assert_allclose(drawn[its], 1, atol=1e-3)
    np.testing.assert_allclose(pressed[its], 1, atol=1e-3)
    assert view.points[its, 1].max() == pytest.approx(high)


def test_the_colours_of_bones_and_of_parts(post):
    mesh, _ = post
    view = clay.Clay(mesh)
    paint, names = view._painted("bones", view.moment())
    assert [n for n, _ in names] == ["low", "top"]
    for where, (_, color) in zip((view.points[:, 1] < .7, view.points[:, 1] > 1.3), names):
        np.testing.assert_allclose(paint[where], np.broadcast_to(color, paint[where].shape), atol=1e-6)
    with pytest.raises(ValueError, match="it has no parts"):
        view.pictures(["side"], color="parts", size=SMALL)
    with pytest.raises(ValueError, match="no colours 'bone'; there are clay, parts"):
        view.pictures(["side"], color="bone", size=SMALL)

    parts = sdf.Parts()
    parts.join("body", lambda p: sdf.capsule(p, (0, 0, -.5), (0, 0, .5), .3), (-.3, -.3, -.8), (.3, .3, .8))
    parts.join("ear", lambda p: sdf.capsule(p, (.15, .2, .5), (.25, .8, .5), .06), (.05, .1, .4), (.35, .9, .6), blend=.1)
    hare = clay.Clay(parts, low=(-1, -1, -1.2), high=(1, 1.2, 1.2), cell=.05)
    paint, names = hare._painted("parts", hare.moment())
    assert [n for n, _ in names] == ["body", "ear"]
    np.testing.assert_allclose(paint[np.argmax(hare.points[:, 1])], names[1][1], atol=.02)
    assert hare.points[hare.region("ear"), 1].min() > .2
    with pytest.raises(ValueError, match="needs the box it is in"):
        clay.Clay(parts)


def test_what_is_left_out_and_what_is_not():
    box, plain = tp.BoxGeometry(1, 1, 1), tp.MeshStandardMaterial()
    corners = len(box.get_attribute("position"))
    scene = tp.Scene()
    scene.add(tp.Mesh(box, plain))
    for material in (tp.MeshStandardMaterial(transparent=True, opacity=.4), tp.MeshStandardMaterial(alpha_test=.5)):
        scene.add(tp.Mesh(box, material))
    gone = tp.Mesh(box, plain)
    gone.visible = False
    levels = tp.LOD()
    levels.add_level(tp.Mesh(box, plain), 0)
    levels.add_level(tp.Mesh(box, plain), 10)
    levels.children[0].visible = False  # as when it was last seen from afar
    many = tp.InstancedMesh(box, plain, 3)
    many.position.y = 2
    for i in range(3):
        many.set_matrix_at(i, tp.Matrix4().make_translation(2 * i, 0, 0))
    scene.add(gone, levels, many)
    view = clay.Clay(scene)
    assert len(view.points) == corners * (1 + 1 + 3)
    np.testing.assert_allclose(view.high, (4.5, 2.5, .5))
    assert len(clay.Clay(scene, skip=lambda m: isinstance(m, tp.InstancedMesh)).points) == corners * 4
    with pytest.raises(ValueError, match="no mesh to see"):
        clay.Clay(tp.Group())
    with pytest.raises(TypeError, match="cannot show a int"):
        clay.Clay(3)


def test_a_mirrored_one_is_not_inside_out():
    mesh = tp.Mesh(tp.SphereGeometry(1), tp.MeshStandardMaterial())
    right = clay.Clay(mesh).pictures(["front"], size=SMALL)["front", None]
    mesh.scale.x = -1
    left = clay.Clay(mesh).pictures(["front"], size=SMALL)["front", None]
    assert np.abs(left.astype(int) - right).mean() < 1


def test_stepping_goes_on_and_begins_again():
    did = []
    pose = clay.stepping(did.append, lambda: did.append("start"), dt=.1)
    pose(.3)
    pose(.5)
    assert did == ["start", *[.1] * 5]
    pose(.2)
    assert did[6:] == ["start", .1, .1]
    pose = clay.stepping(did.append)
    pose(1)
    with pytest.raises(ValueError, match="needs a start"):
        pose(0)


@pytest.fixture
def jumper(tmp_path):
    """A file with a triangle in it, and a clip in which it goes up by one in a second."""
    arrays = [np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.float32([0, 1]), np.float32([[0, 0, 0], [0, 1, 0]])]
    data, views = b"", []
    for a in arrays:
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": a.nbytes})
        data += a.tobytes()
    path = tmp_path / "jumper.gltf"
    path.write_text(json.dumps({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "animations": [{"name": "Jump", "samplers": [{"input": 1, "output": 2}], "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                      {"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1]},
                      {"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"}],
        "bufferViews": views,
        "buffers": [{"byteLength": len(data), "uri": "data:application/octet-stream;base64," + base64.b64encode(data).decode()}]}))
    return path


def test_a_clip_of_a_file(jumper):
    view = clay.Clay(jumper, "Jump")
    floors = [view.moment(t).floor for t in (0, .5, 1)]
    np.testing.assert_allclose(floors, (0, -.35, -.85), atol=.01)  # followed up, but for its bobbing
    with pytest.raises(ValueError, match="no clip 'Run'; there are Jump"):
        clay.Clay(jumper, "Run")
    with pytest.raises(FileNotFoundError, match="nowhere"):
        clay.Clay("nowhere.glb")


def test_from_the_command_line(jumper, tmp_path, capsys):
    out = tmp_path / "sheets" / "jump.png"
    clay.main([str(jumper), "--clip", "Jump", "--at", "0,1", "--views", "front,side:feet,top", "--size", "100", "80", "--report", "--out", str(out)])
    said = capsys.readouterr().out
    assert "1 triangles, 0 bones" in said and "1.00 s: nothing" in said
    assert read_png(out).shape == (80 * 2 + 6, 100 * 3 + 12, 3)

    script = tmp_path / "ball.py"
    script.write_text("import threepp as tp\nfrom threepp import sdf\n"
                      "def solid(p):\n    return sdf.sphere(p, (0, 0, 0), 1)\n"
                      "def made():\n    return tp.SphereGeometry(1)\n")
    for what, more in (("solid", ["--box", "-2", "-2", "-2", "2", "2", "2", "--cell", ".2"]), ("made", [])):
        clay.main([f"{script}:{what}", *more, "--size", "80", "80", "--out", str(out)])
        assert on(read_png(out)).any()

    for wrong, message in ((["--clip", "Run"], "there is no clip 'Run'; there are Jump"), (["--views", "middle"], "there is no view 'middle'"),
                           (["--color", "parts"], "it has no parts"), (["--views", "side:knee"], "there is no 'knee' to look at")):
        with pytest.raises(SystemExit, match=message):
            clay.main([str(jumper), *wrong, "--out", str(out)])


def test_the_window_without_a_window(post):
    mesh, top = post
    view = clay.Clay(mesh, lambda t: top.quaternion.set(*quaternion((1, 0, 0), t)))
    picture = view.show("stretch", (200, 160), frames=3)
    assert picture.shape == (160, 200, 3) and on(picture).any()
