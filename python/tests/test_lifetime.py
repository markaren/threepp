"""Object lifetimes across the bindings: a node fetched from a tree keeps only itself alive.

Object3D.parent, get_object_by_name and a light's get_target were bound with
py::keep_alive<0, 1>: the node handed back kept `self` alive through pybind11's patient
table, which the garbage collector cannot see. A lookup that returned `self` made it
immortal, `x.parent` tied x to a long-lived parent for good, and a clone's root and its
nodes, fetched from each other, kept each other alive in a cycle: the dune buggy's cloned
opponent cars never died (about 80 MB of GPU memory and 250 MB of RAM per race of five).
"""
import gc
import weakref

import numpy as np
import pytest

import threepp as tp


def _car():
    """A small car-like rig: a root, a body mesh, four named wheels under the body."""
    root = tp.Group()
    root.name = "car"
    body = tp.Mesh(tp.BoxGeometry(2.0, 0.5, 4.0), tp.MeshStandardMaterial())
    body.name = "body"
    root.add(body)
    for i in range(4):
        wheel = tp.Mesh(tp.BoxGeometry(0.4, 0.8, 0.8), tp.MeshStandardMaterial())
        wheel.name = f"wheel_{i}"
        wheel.position.set(-1.0 if i % 2 else 1.0, 0.0, -1.5 if i < 2 else 1.5)
        body.add(wheel)
    return root


def _alive(refs):
    gc.collect()
    return [name for name, r in refs.items() if r() is not None]


def test_a_clone_and_its_looked_up_nodes_die():
    template = _car()
    for _ in range(3):  # three opponents, the way a race spawns them
        clone = template.clone()
        refs = {"clone": weakref.ref(clone)}
        # The rig's lookups: wheels by name from the root, the body back up through .parent.
        for i in range(4):
            wheel = clone.get_object_by_name(f"wheel_{i}")
            assert wheel is not None and wheel.name == f"wheel_{i}"
            refs[f"wheel_{i}"] = weakref.ref(wheel)
            body = wheel.parent
            assert body is not None and body.name == "body"
            refs[f"body via wheel_{i}"] = weakref.ref(body)
            assert body.parent is clone  # the root's own proxy, not a second one
        del clone, wheel, body
        assert _alive(refs) == []
    # The template is still whole and still usable.
    assert template.get_object_by_name("wheel_3").parent.name == "body"


def test_a_lookup_that_returns_self_lets_it_die():
    obj = tp.Group()
    obj.name = "me"
    assert obj.get_object_by_name("me") is obj
    ref = weakref.ref(obj)
    del obj
    assert _alive({"obj": ref}) == []


def test_reading_parent_does_not_tie_a_child_to_its_parent():
    scene = tp.Scene()
    child = tp.Mesh(tp.BoxGeometry(), tp.MeshBasicMaterial())
    scene.add(child)
    assert child.parent is scene
    scene.remove(child)
    ref = weakref.ref(child)
    del child
    assert _alive({"child": ref}) == []  # while the scene lives on
    assert scene is not None


def test_a_light_target_lookup_keeps_only_what_it_must():
    # A target the scene owns: looking it up does not tie the light to it.
    scene = tp.Scene()
    target = tp.Object3D()
    scene.add(target)
    light = tp.SpotLight(0xffffff, 1.0)
    light.set_target(target)
    assert light.get_target() is target
    ref = weakref.ref(light)
    del light
    assert _alive({"light": ref}) == []

    # The built-in default target lives inside its light: its proxy keeps the light alive,
    # and the light goes with the proxy.
    light = tp.DirectionalLight(0xffffff, 1.0)
    default_target = light.get_target()
    ref = weakref.ref(light)
    del light
    assert _alive({"light": ref}) == ["light"]
    default_target.position.set(1.0, 2.0, 3.0)  # the target is still there to write to
    assert default_target.position.y == 2.0
    del default_target
    assert _alive({"light": ref}) == []


def _witness(node):
    """A weakref that dies with the C++ side of `node`: the helper put in it holds the Python box."""
    box = tp.Box3(tp.Vector3(0, 0, 0), tp.Vector3(1, 1, 1))
    node.add(tp.Box3Helper(box))
    return weakref.ref(box)


def _at(position):
    return position.x, position.y, position.z


def test_a_light_keeps_the_target_it_was_given():
    def lamp():
        light, target = tp.SpotLight(), tp.Object3D()
        target.position.set(1, 2, 3)
        light.set_target(target)
        return light  # the only name of the target ends here

    light = lamp()
    others = [tp.Object3D() for _ in range(200)]
    for other in others:
        other.position.set(100, 0, 0)
    target = light.get_target()
    assert _at(target.position) == (1, 2, 3)
    assert all(target is not other for other in others)

    # ... and one that was taken out of the scene.
    scene, aim = tp.Scene(), tp.Group()
    aim.position.set(4, 5, 6)
    scene.add(aim, light)
    light.set_target(aim)
    scene.remove(aim)
    del aim
    gc.collect()
    assert _at(light.get_target().position) == (4, 5, 6)


@pytest.mark.parametrize("aimed_first", [False, True])
def test_a_light_below_its_own_target_does_not_keep_it_alive(aimed_first):
    car, lamp = tp.Group(), tp.SpotLight()
    car.position.set(7, 0, 0)
    witness = _witness(car)
    if aimed_first:
        lamp.set_target(car)
        car.add(lamp)
    else:
        car.add(lamp)
        lamp.set_target(car)
    car.update_matrix_world()
    assert lamp.get_target() is car
    del car
    gc.collect()
    assert witness() is None
    assert _at(lamp.get_target().position) == (0, 0, 0)  # back to the built-in target

    # A target below the light goes with it.
    light, aim = tp.DirectionalLight(), tp.Object3D()
    witness = _witness(light)
    light.add(aim)
    light.set_target(aim)
    light.update_matrix_world()
    assert light.get_target() is aim
    del light, aim
    gc.collect()
    assert witness() is None


def test_a_hit_keeps_the_object_it_is_on():
    scene = tp.Scene()
    scene.add(tp.Mesh(tp.BoxGeometry(), tp.MeshBasicMaterial()))
    scene.children[0].name = "crate"
    scene.update_matrix_world()
    # The ray meets the diagonal of the front face: both of its triangles are hit.
    hits = tp.Raycaster(tp.Vector3(0, 0, 5), tp.Vector3(0, 0, -1)).intersect_objects(scene.children)
    assert len(hits) == 2
    for hit in hits:
        scene.remove(hit.object)
    gc.collect()
    assert len(scene.children) == 0
    assert [hit.object.name for hit in hits] == ["crate", "crate"]


HELPERS = {
    "DirectionalLight": (tp.DirectionalLight, tp.DirectionalLightHelper),
    "PointLight": (tp.PointLight, tp.PointLightHelper),
    "SpotLight": (tp.SpotLight, tp.SpotLightHelper),
    "HemisphereLight": (tp.HemisphereLight, tp.HemisphereLightHelper),
    "Camera": (tp.PerspectiveCamera, tp.CameraHelper),
}


@pytest.mark.parametrize("name", list(HELPERS))
def test_a_helper_stays_as_it_was_when_its_object_is_gone(name):
    make, helper = HELPERS[name]
    scene, watched = tp.Scene(), make()
    scene.add(helper(watched))
    watched.position.set(1, 2, 3)
    watched.update_matrix_world()
    scene.update_matrix_world()
    assert _at(scene.children[0].get_world_position()) == (1, 2, 3)

    witness = _witness(watched)
    del watched
    gc.collect()
    assert witness() is None  # the helper does not keep it
    others = [make() for _ in range(200)]
    for other in others:
        other.position.set(9, 9, 9)
        other.update_matrix_world()
    scene.children[0].update()
    scene.update_matrix_world()
    assert _at(scene.children[0].get_world_position()) == (1, 2, 3)


def test_a_skeleton_helper_stays_as_it_was_when_its_skeleton_is_gone():
    scene, rig, hip, knee = tp.Scene(), tp.Group(), tp.Bone(), tp.Bone()
    knee.position.set(0, -2, 0)
    hip.add(knee)
    rig.add(hip)
    scene.add(rig, tp.SkeletonHelper(rig))
    scene.update_matrix_world()
    helper = scene.children[1]
    line = helper.geometry.get_attribute("position")
    assert line.tolist() == [[0, -2, 0], [0, 0, 0]]

    scene.remove(rig)
    del rig, hip, knee
    gc.collect()
    others = [tp.Bone() for _ in range(200)]
    for parent, child in zip(others[::2], others[1::2]):
        child.position.set(9, 9, 9)
        parent.add(child)
        parent.update_matrix_world()
    scene.update_matrix_world()
    assert helper.geometry.get_attribute("position").tolist() == line.tolist()


@pytest.mark.parametrize("name", ["position", "normal"])
def test_a_cloth_raises_when_its_attribute_was_replaced(name):
    geometry = tp.PlaneGeometry(1, 1, 3, 3)
    cloth = tp.ClothMesh(geometry)
    cloth.update(0.01)
    geometry.update_attribute(name, geometry.get_attribute(name))  # in place: the same attribute
    cloth.update(0.01)
    geometry.set_attribute(name, np.zeros((16, 3), np.float32))
    with pytest.raises(RuntimeError, match="replaced"):
        cloth.update(0.01)
    with pytest.raises(RuntimeError, match="replaced"):
        cloth.write()


# --- PhysX handles. An articulation, a link or a body is a thin handle on raw PhysX pointers
# that the world owns, so it must keep its world alive. A tuple or a list is no weakref nurse
# for pybind11's keep_alive: load_articulation, add_static_trimesh_tree, add_instanced and
# Articulation.links returned handles that nothing tied to the world, and a helper that
# returned only the articulation let the world be collected under it.
#
# A leak is just as visible: PhysX allows one world per process, so one that is never
# collected makes the next tp.PhysxWorld() refuse to construct.

needs_physx = pytest.mark.skipif(not tp.HAS_PHYSX, reason="built without the PhysX backend")

ARM_URDF = """<?xml version="1.0"?>
<robot name="arm">
  <link name="base">
    <inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><geometry><box size="0.2 0.2 0.2"/></geometry></visual>
    <collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision>
  </link>
  <link name="upper">
    <inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><origin xyz="0 0 0.25"/><geometry><box size="0.1 0.1 0.5"/></geometry></visual>
    <collision><origin xyz="0 0 0.25"/><geometry><box size="0.1 0.1 0.5"/></geometry></collision>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/>
    <child link="upper"/>
    <origin xyz="0 0 0.1"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="100" velocity="5"/>
  </joint>
</robot>
"""


def _a_box():
    return tp.Mesh(tp.BoxGeometry(0.5, 0.5, 0.5), tp.MeshStandardMaterial())


def _a_world_is_gone_and_a_new_one_can_be_made(world_ref):
    assert _alive({"world": world_ref}) == [], "the world outlived every handle on it"
    tp.PhysxWorld()  # raises while another world is alive


def test_a_box_helper_keeps_the_box_it_draws():
    # The helper draws the Box3 it was given, which Python owns. Only the helper's Python
    # object kept the box alive, and that one is gone as soon as the scene has the helper.
    scene = tp.Scene()
    box = tp.Box3(tp.Vector3(1, 2, 3), tp.Vector3(3, 6, 9))
    scene.add(tp.Box3Helper(box))
    refs = {"box": weakref.ref(box)}
    del box
    assert _alive(refs) == ["box"]
    others = [tp.Box3(tp.Vector3(-i, -i, -i), tp.Vector3(i, i, i)) for i in range(1, 2000)]
    scene.update_matrix_world()
    helper = scene.children[0]
    assert (helper.position.x, helper.position.y, helper.position.z) == (2, 4, 6)
    assert (helper.scale.x, helper.scale.y, helper.scale.z) == (1, 2, 3)
    assert len(others) == 1999

    # It goes on following the box ...
    refs["box"]().max().x = 5
    scene.update_matrix_world()
    assert (helper.position.x, helper.scale.x) == (3, 2)

    # ... and lets it go when it goes itself.
    scene.remove(helper)
    del helper
    assert _alive(refs) == []

@needs_physx
def test_a_loaded_articulation_keeps_its_world_alive(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text(ARM_URDF)

    def load():
        world = tp.PhysxWorld(gravity=tp.Vector3(0, 0, 0))
        articulation, meshes, _ = world.load_articulation(str(path), fixed_base=True)
        return weakref.ref(world), articulation, meshes  # a helper: no word of the world

    world_ref, articulation, meshes = load()
    assert _alive({"world": world_ref}) == ["world"], "the world was collected under its articulation"
    assert len(articulation.joint_positions()) == 1  # and the articulation still stands on live PhysX
    assert articulation.link("upper").position.distance_to(articulation.link("base").position) > 0.05
    del articulation
    _a_world_is_gone_and_a_new_one_can_be_made(world_ref)
    assert len(meshes) == 2  # the caller's list keeps its meshes when the world is gone


@needs_physx
@pytest.mark.parametrize("how", ["loaded", "built"])
def test_a_world_keeps_the_meshes_of_a_robot_nobody_holds(how, tmp_path):
    # A finalized robot stays in the scene until its world goes, and every step writes the links'
    # poses into their meshes. Only the Articulation kept those of a robot built by hand, and only
    # the returned list those of a loaded one: drop it, and the next step wrote into freed memory.
    path = tmp_path / "arm.urdf"
    path.write_text(ARM_URDF)

    def add_robot(world):
        if how == "loaded":
            _, meshes, _ = world.load_articulation(str(path), fixed_base=True)
        else:
            meshes = [_a_box(), _a_box()]
            articulation = world.create_articulation(fixed_base=True)
            base = articulation.add_link(meshes[0])
            articulation.add_link(meshes[1], parent=base, axis=(0, 0, 1), anchor=(0, 0, 0))
            articulation.finalize()
        return {f"mesh {i}": weakref.ref(mesh) for i, mesh in enumerate(meshes)}

    world = tp.PhysxWorld(gravity=tp.Vector3(0, 0, 0))
    refs = add_robot(world)
    assert _alive(refs) == ["mesh 0", "mesh 1"], "the world steps a robot whose meshes are gone"
    world.step(1.0 / 60.0)
    world_ref = weakref.ref(world)
    del world
    _a_world_is_gone_and_a_new_one_can_be_made(world_ref)
    assert _alive(refs) == [], "the meshes outlived the world that kept them"


@needs_physx
def test_a_world_keeps_the_meshes_it_writes_to(tmp_path):
    # A step ends with a pose written into the mesh of every link. Once the list that
    # load_articulation returned was gone, or the handle of an articulation made by hand,
    # it was written into freed memory.
    path = tmp_path / "arm.urdf"
    path.write_text(ARM_URDF)
    world = tp.PhysxWorld(gravity=tp.Vector3(0, -9.81, 0))
    articulation, meshes, _ = world.load_articulation(str(path))
    refs = {f"loaded {i}": weakref.ref(mesh) for i, mesh in enumerate(meshes)}
    del meshes
    built, box = world.create_articulation(), _a_box()
    built.add_link(box)
    built.finalize()
    refs["added"] = weakref.ref(box)
    del built, box
    assert _alive(refs) == ["loaded 0", "loaded 1", "added"]
    for _ in range(10):
        world.step(1.0 / 60.0)
    assert refs["loaded 0"]().position.y < 0 and refs["added"]().position.y < 0

    world_ref = weakref.ref(world)
    del world, articulation
    _a_world_is_gone_and_a_new_one_can_be_made(world_ref)
    assert _alive(refs) == []


@needs_physx
def test_the_links_of_an_articulation_keep_it_and_its_world_alive():
    def build():
        world = tp.PhysxWorld(gravity=tp.Vector3(0, 0, 0))
        articulation = world.create_articulation(fixed_base=True)
        base = articulation.add_link(_a_box())
        articulation.add_link(_a_box(), parent=base, axis=(0, 0, 1), anchor=(0, 0, 0))
        articulation.finalize()
        return weakref.ref(world), weakref.ref(articulation), articulation.links

    world_ref, articulation_ref, links = build()  # only the list of links leaves build()
    assert _alive({"world": world_ref, "articulation": articulation_ref}) == ["world", "articulation"]
    assert links[0].is_root and not links[1].is_root
    assert isinstance(links[1].joint_position, float)  # a read through live PhysX memory
    del links
    assert _alive({"articulation": articulation_ref}) == []
    _a_world_is_gone_and_a_new_one_can_be_made(world_ref)


@needs_physx
def test_bodies_added_in_bulk_keep_the_world_alive():
    def build():
        world = tp.PhysxWorld()
        instanced = tp.InstancedMesh(tp.BoxGeometry(), tp.MeshStandardMaterial(), 3)
        for i in range(3):
            matrix = tp.Matrix4()
            matrix.set_position(i * 2.0, 5.0, 0.0)
            instanced.set_matrix_at(i, matrix)
        instanced.instance_matrix_needs_update()
        tree = tp.Group()
        tree.add(_a_box(), _a_box())
        return weakref.ref(world), world.add_instanced(instanced, density=50), \
            world.add_static_trimesh_tree(tree), (instanced, tree)

    world_ref, instances, statics, owners = build()
    assert _alive({"world": world_ref}) == ["world"], "the world was collected under its bodies"
    assert len(instances) == 3 and len(statics) == 2
    assert instances[2].position.x == 4.0 and statics[0].is_dynamic is False  # live PhysX reads
    del instances
    assert _alive({"world": world_ref}) == ["world"], "the static bodies still need it"
    del statics
    _a_world_is_gone_and_a_new_one_can_be_made(world_ref)
    assert owners  # the meshes outlive the world: the world only borrows them


@needs_physx
def test_close_lets_a_world_go_whose_callback_captures_a_body():
    # A substep callback lives in C++: a closure over a body, which keeps its world alive, tied
    # the world to itself where the garbage collector cannot see, and no new world could be made.
    world = tp.PhysxWorld()
    body = world.add(_a_box())
    heights = []
    world.on_pre_substep(lambda dt: heights.append(body.position.y))
    world.step(1.0 / 60.0)
    assert len(heights) == 1
    world_ref = weakref.ref(world)
    world.close()
    world.step(1.0 / 60.0)
    assert len(heights) == 1, "a closed world still calls its callbacks"
    del world, body
    _a_world_is_gone_and_a_new_one_can_be_made(world_ref)


@needs_physx
def test_a_registered_load_cell_does_not_keep_its_world_alive():
    # world -> registered sensor -> articulation -> world was a keep_alive cycle
    def build():
        world = tp.PhysxWorld(gravity=tp.Vector3(0, 0, 0))
        articulation = world.create_articulation(fixed_base=True)
        base = articulation.add_link(_a_box())
        arm = _a_box()
        link = articulation.add_link(arm, parent=base, axis=(0, 0, 1), anchor=(0, 0, 0))
        articulation.finalize()
        sensor = tp.ForceTorqueSensor(arm, articulation, link)
        world.register_sensor(sensor)
        world.step(1.0 / 60.0)
        assert sensor.available > 0
        return weakref.ref(world), sensor

    world_ref, sensor = build()
    assert _alive({"world": world_ref}) == ["world"], "the world was collected under its sensor"
    del sensor
    _a_world_is_gone_and_a_new_one_can_be_made(world_ref)
