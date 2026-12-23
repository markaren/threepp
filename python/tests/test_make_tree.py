"""tp.make_tree: a generated tree at four levels of detail."""
import numpy as np
import pytest

import threepp as tp


@pytest.mark.parametrize("preset, mapped, away", [(0, True, 22.0), (2, False, 22.0), (4, False, 22.0), (5, False, 10.0)])  # an oak's leaves are cards; a birch's, a pine's needles and a hazel's are meshes
def test_the_levels_draw_with_their_own_materials(renderer, preset, mapped, away):
    """The materials come back as what they are: as a bare Material they broke the next render of a Mesh made from them."""
    params = tp.TreeParams()
    tp.apply_tree_preset(preset, params)
    levels = tp.make_tree(params)
    assert len(levels) == 4
    camera = tp.PerspectiveCamera(50, 200 / 150, 0.1, 200)
    camera.position.set(0.0, 6.0, away)
    camera.look_at(0.0, 0.23 * away, 0.0)
    for level in levels:
        assert isinstance(level["trunk_material"], tp.MeshStandardMaterial)
        assert isinstance(level["foliage_material"], tp.MeshPhysicalMaterial)
        assert (level["foliage_material"].map is not None) == mapped
        scene = tp.Scene()
        scene.background = tp.Color(1.0, 1.0, 1.0)
        scene.add(tp.HemisphereLight(0xffffff, 0x888888, 3.0))
        for part in ("trunk", "foliage"):
            scene.add(tp.Mesh(level[part], level[part + "_material"]))
        renderer.render(scene, camera)
        picture = np.asarray(renderer.read_pixels())[..., :3].astype(int)
        assert (np.abs(picture - picture[0, 0]).max(axis=-1) > 20).mean() > 0.02


def test_a_spruce_is_needles_without_a_map(renderer):
    """A spruce's needles are geometry with their colour in the vertices: no map and no cutout, however far off."""
    params = tp.TreeParams()
    tp.apply_tree_preset(1, params)
    assert params.leaf_style == tp.LeafStyle.Needle
    assert tp.make_foliage_texture(params) is None
    assert tp.foliage_alpha_test(params) == 0.0
    levels = tp.make_tree(params)
    for level in levels:
        assert level["foliage_material"].map is None
        assert level["foliage_material"].alpha_test == 0.0
        assert "uv" not in level["foliage"].attribute_names()
    assert levels[1]["triangles"] < levels[0]["triangles"] / 5
    assert levels[2]["triangles"] < levels[1]["triangles"] / 4

    # the mesh for a tree that a whole stand is instanced from
    generator = tp.TreeGenerator(params.seed)
    generator.build_skeleton(params)
    stand = generator.make_leaf_geometry(params, foliage=0.25)
    assert len(stand.get_index()) // 3 < 20000
    assert len(generator.make_trunk_geometry(params, min_radius=0.012).get_index()) < len(generator.make_trunk_geometry(params).get_index())

    # drawn without a map it is still a green tree
    camera = tp.PerspectiveCamera(50, 200 / 150, 0.1, 200)
    camera.position.set(0.0, 6.0, 22.0)
    camera.look_at(0.0, 5.0, 0.0)
    for level in levels[:3]:
        scene = tp.Scene()
        scene.background = tp.Color(1.0, 1.0, 1.0)
        scene.add(tp.HemisphereLight(0xffffff, 0x888888, 3.0))
        scene.add(tp.Mesh(level["foliage"], level["foliage_material"]))
        renderer.render(scene, camera)
        picture = np.asarray(renderer.read_pixels())[..., :3].astype(int)
        tree = np.abs(picture - picture[0, 0]).max(axis=-1) > 20
        assert tree.mean() > 0.02
        r, g, b = picture[tree].mean(axis=0)
        assert g > r and g > b


def test_a_bush_is_as_many_stems_as_asked_for():
    """The bush parameters reach the generator, and each one changes the bush."""
    params = tp.TreeParams()
    tp.apply_tree_preset(6, params)
    assert params.branching_mode == tp.BranchingMode.Bush

    def triangles():
        generator = tp.TreeGenerator(params.seed)
        generator.build_skeleton(params)
        return len(generator.make_trunk_geometry(params, min_radius=0.004).get_index()) // 3

    many = triangles()
    params.stems = 5
    assert params.stems == 5
    assert triangles() < many / 2
    for name, value in (("suckers", 4), ("stool_radius", 0.5), ("stem_lean", 0.25), ("stem_arch", 1.5)):
        before = triangles()
        setattr(params, name, value)
        assert getattr(params, name) == value
        assert triangles() != before
