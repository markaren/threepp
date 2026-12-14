import threepp as tp


def test_model_loader_obj(obj_cube):
    model = tp.ModelLoader().load(obj_cube)
    assert isinstance(model, tp.Group)
    n_meshes = [0]
    model.traverse(lambda o: n_meshes.__setitem__(0, n_meshes[0] + (1 if isinstance(o, tp.Mesh) else 0)))
    assert n_meshes[0] >= 1


def test_scene_environment_and_hdr_background(hdr_env):
    tex = tp.RGBELoader().load(hdr_env)
    scene = tp.Scene()
    # image-based-lighting env map: assignable and clearable
    scene.environment = tex
    assert scene.environment is not None
    scene.environment = None
    assert scene.environment is None
    # HDR as background (the Texture branch of the background setter)
    scene.background = tex
    assert scene.background.is_texture()
    # a solid color still works through the same property
    scene.background = 0x202830
    assert scene.background.is_color()


def _write_tri_gltf(tmp_path, name, **extra):
    """A one-triangle .gltf with `extra` merged into the top-level JSON."""
    import json
    import struct

    (tmp_path / "tri.bin").write_bytes(struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0))
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"uri": "tri.bin", "byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [0, 0, 0], "max": [1, 1, 0]}],
    }
    gltf.update(extra)
    path = tmp_path / name
    path.write_text(json.dumps(gltf))
    return path


def test_gltf_node_extras_become_user_data(tmp_path):
    import json

    path = _write_tri_gltf(
        tmp_path, "extras.gltf",
        nodes=[{"mesh": 0, "name": "handle", "extras": {"role": "grip", "mass": 2.5}}],
        meshes=[{"primitives": [{"attributes": {"POSITION": 0}}], "extras": {"lod": 0, "role": "mesh"}}],
    )
    result = tp.GLTFLoader().load(str(path))
    meshes = []
    result.scene.traverse(lambda o: meshes.append(o) if isinstance(o, tp.Mesh) else None)
    assert len(meshes) == 1
    m = meshes[0]
    assert m.get_user_data("role") == "grip"  # the node's extras win over the mesh's
    assert m.get_user_data("mass") == "2.5"
    assert m.get_user_data("lod") == "0"  # mesh-level extras land too
    assert json.loads(m.get_user_data("extras")) == {"role": "grip", "mass": 2.5}


def test_gltf_material_variants(tmp_path):
    path = _write_tri_gltf(
        tmp_path, "variants.gltf",
        extensionsUsed=["KHR_materials_variants"],
        extensions={"KHR_materials_variants": {"variants": [{"name": "summer"}, {"name": "autumn"}]}},
        meshes=[{"primitives": [{"attributes": {"POSITION": 0}, "material": 0,
                                 "extensions": {"KHR_materials_variants": {"mappings": [
                                     {"material": 1, "variants": [1]}]}}}]}],
        materials=[{"name": "leaf_green", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.6, 0.1, 1.0]}},
                   {"name": "leaf_gold", "pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.7, 0.1, 1.0]}}],
    )
    result = tp.GLTFLoader().load(str(path))
    assert result.variant_names == ["summer", "autumn"]
    meshes = []
    result.scene.traverse(lambda o: meshes.append(o) if isinstance(o, tp.Mesh) else None)
    m = meshes[0]
    assert m.material.name == "leaf_green"
    # looked up without applying: the variant's material, the default where the variant does not list the mesh
    assert result.variant_material("autumn", m).name == "leaf_gold"
    assert result.variant_material("summer", m).name == "leaf_green"
    assert m.material.name == "leaf_green"
    result.apply_variant("autumn")
    assert m.material.name == "leaf_gold"
    result.reset_variants()
    assert m.material.name == "leaf_green"
    import pytest
    with pytest.raises(ValueError):
        result.apply_variant("winter")


def test_loaders_take_non_ascii_and_pathlib_paths(tmp_path):
    # A str path is UTF-8 and must reach the file system as such (not be read in the
    # ANSI code page), and a pathlib.Path is a path like any other.
    folder = tmp_path / "modèle-ø"
    folder.mkdir()
    obj = folder / "tri.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1\n")
    gltf = _write_tri_gltf(folder, "tri.gltf")

    def mesh_count(root):
        meshes = []
        root.traverse(lambda o: meshes.append(o) if isinstance(o, tp.Mesh) else None)
        return len(meshes)

    for path in (str(obj), obj):
        model = tp.ModelLoader().load(path)
        assert model is not None and mesh_count(model) == 1, f"ModelLoader could not load {path!r}"
        assert mesh_count(tp.OBJLoader().load(path)) == 1
    for path in (str(gltf), gltf):
        assert mesh_count(tp.GLTFLoader().load(path).scene) == 1


def test_fetch_file_refuses_half_a_file(tmp_path, monkeypatch):
    """A connection that closes early ends the read without an error; the stump must not be taken for the file."""
    import io
    import urllib.request
    from email.message import Message

    import pytest
    from threepp.utils import fetch_file

    def answers(body, length):
        resp = io.BytesIO(body)
        resp.headers = Message()
        resp.headers["Content-Length"] = str(length)
        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: resp)
    answers(b"x" * 300, 1000)
    with pytest.raises(OSError, match="300 of 1000"):
        fetch_file("http://localhost/a.hdr", tmp_path)
    assert list(tmp_path.iterdir()) == []
    answers(b"x" * 1000, 1000)
    assert fetch_file("http://localhost/a.hdr", tmp_path) == str(tmp_path / "a.hdr")
    assert (tmp_path / "a.hdr").stat().st_size == 1000
