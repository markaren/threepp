import pytest

import threepp as tp

MATERIAL_CTORS = [
    tp.MeshStandardMaterial, tp.MeshPhongMaterial, tp.MeshLambertMaterial,
    tp.MeshBasicMaterial, tp.MeshNormalMaterial, tp.PointsMaterial,
    tp.LineBasicMaterial, tp.SpriteMaterial, tp.ShadowMaterial,
]

LONG = "material_name_long_enough_to_force_heap_allocation_xxxxxx"


@pytest.mark.parametrize("ctor", MATERIAL_CTORS, ids=lambda c: c.__name__)
def test_material_base_fields_virtual_base(ctor):
    # Material is a virtual base — exercise the std::string `name` write that
    # used to corrupt memory, repeated to surface intermittent corruption.
    for _ in range(40):
        m = ctor()
        m.name = LONG
        assert m.name == LONG
        m.opacity = 0.5
        assert abs(m.opacity - 0.5) < 1e-6
        m.transparent = True
        assert m.transparent is True
        m.side = tp.Side.Double
        assert m.side == tp.Side.Double


def test_standard_material_pbr_fields():
    m = tp.MeshStandardMaterial()
    m.roughness = 0.25
    m.metalness = 0.8
    m.emissive = 0x111111
    m.emissive_intensity = 2.0
    m.flat_shading = True
    assert abs(m.roughness - 0.25) < 1e-6
    assert abs(m.metalness - 0.8) < 1e-6
    assert m.flat_shading is True


def test_texture_slot_assignable():
    m = tp.MeshStandardMaterial()
    tex = tp.Texture()
    m.map = tex
    assert m.map is not None


def test_scene_override_material():
    # A plain member of the abstract Material, whose concrete types have it as a virtual
    # base: pybind11 has to move the pointer, both ways.
    scene = tp.Scene()
    assert scene.override_material is None
    for make in (tp.MeshNormalMaterial, tp.MeshBasicMaterial, tp.MeshStandardMaterial, tp.MeshPhysicalMaterial,
                 tp.MeshLambertMaterial, tp.MeshPhongMaterial, tp.MeshDepthMaterial):
        material = make()
        material.name = make.__name__
        scene.override_material = material
        assert scene.override_material is material
        del material
        assert type(scene.override_material) is make  # the scene holds it
        assert scene.override_material.name == make.__name__
        # ... and what it hands back is as good as the one it was given
        mesh = tp.Mesh(tp.BoxGeometry(), scene.override_material)
        assert type(mesh.material) is make and mesh.material.name == make.__name__
    scene.override_material = None
    assert scene.override_material is None
    with pytest.raises(TypeError, match="Material"):
        scene.override_material = "red"
