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


ALL_CTORS = [*MATERIAL_CTORS, tp.MeshPhysicalMaterial, tp.MeshDepthMaterial]


def _properties(cls):
    return sorted(n for n in dir(cls) if isinstance(getattr(cls, n), property))


@pytest.mark.parametrize("ctor", ALL_CTORS, ids=lambda c: c.__name__)
def test_every_property_is_a_constructor_keyword(ctor):
    """Each property, given its own default, one at a time and all at once."""
    default = ctor()
    names = _properties(ctor)
    assert {"name", "opacity", "side", "visible"} <= set(names)
    for name in names:
        value = getattr(default, name)
        assert getattr(ctor(**{name: value}), name) == value, name
    everything = ctor(**{n: getattr(default, n) for n in names})
    assert type(everything) is ctor


def test_constructor_keywords_set_what_assignment_sets():
    tex = tp.Texture()
    given = tp.MeshPhysicalMaterial(color=0x336699, emissive="white", roughness=0.25, metalness=1, map=tex,
                                    ior=1.33, transmission=0.9, side=tp.Side.Double, transparent=True, name=LONG)
    assigned = tp.MeshPhysicalMaterial()
    assigned.color, assigned.emissive, assigned.roughness, assigned.metalness = 0x336699, "white", 0.25, 1
    assigned.map, assigned.ior, assigned.transmission = tex, 1.33, 0.9
    assigned.side, assigned.transparent, assigned.name = tp.Side.Double, True, LONG
    for name in _properties(tp.MeshPhysicalMaterial):
        assert getattr(given, name) == getattr(assigned, name), name
    assert given.color == tp.Color(0x336699) and given.emissive == tp.Color(1, 1, 1)
    assert given.ior == pytest.approx(1.33) and given.map is tex
    # a Color is copied in, as by assignment
    red = tp.Color(1, 0, 0)
    copy = tp.MeshBasicMaterial(color=red)
    red.set_rgb(0, 0, 0)
    assert copy.color == tp.Color(1, 0, 0)
    assert tp.MeshStandardMaterial(map=None).map is None


@pytest.mark.parametrize("bad", ["colour", "dispose", "needs_update", "set_terrain_band", "__class__", "type"])
def test_constructor_rejects_what_is_no_property(bad):
    with pytest.raises(TypeError, match=rf"MeshStandardMaterial\(\) got an unexpected keyword argument '{bad}'"):
        tp.MeshStandardMaterial(roughness=0.5, **{bad: 1})


def test_constructor_names_the_keyword_with_a_bad_value():
    with pytest.raises(TypeError, match=r"MeshStandardMaterial\(\): bad value for 'roughness', got str") as e:
        tp.MeshStandardMaterial(color=0xff0000, roughness="shiny")
    assert isinstance(e.value.__cause__, TypeError)  # the setter's own message, with the types it takes
    with pytest.raises(TypeError):
        tp.MeshStandardMaterial(0xff0000)  # keywords only


def test_constructor_keywords_through_a_python_subclass():
    class Brass(tp.MeshStandardMaterial):
        def __init__(self, **kw):
            super().__init__(**{"color": 0xc9a24a, "metalness": 1.0, **kw})

    m = Brass(roughness=0.3)
    assert m.metalness == 1.0 and m.roughness == pytest.approx(0.3) and m.color == tp.Color(0xc9a24a)
    mesh = tp.Mesh(tp.BoxGeometry(), m)
    assert mesh.material.metalness == 1.0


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
