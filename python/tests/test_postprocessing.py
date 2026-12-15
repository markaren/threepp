"""The GL studio kit: shadow/scene/texture/material knobs, RoomEnvironment +
PMREMGenerator, and the EffectComposer with a GTAOPass.

Named to sort AFTER test_imgui.py: that module makes a second headless GL
context current and nothing makes the session `renderer` fixture's context
current again, so a session renderer first created before it (as a file
named test_gl_*.py would) renders nothing in every later test.
"""

import threepp as tp


def _camera():
    cam = tp.PerspectiveCamera(50, 200 / 150, 0.1, 100)
    cam.position.set(0, 0, 3.2)
    cam.look_at(0, 0, 0)
    return cam


def test_new_properties_round_trip():
    light = tp.DirectionalLight()
    light.shadow.intensity = 0.25
    light.shadow.radius = 4.0
    scene = tp.Scene()
    scene.background_blurriness = 0.5
    scene.background_intensity = 2.0
    scene.environment_intensity = 0.5
    scene.environment_rotation.y = 0.75  # in-place, like Object3D.rotation
    scene.background_rotation.x = -0.5
    tex = tp.Texture()
    tex.channel = 1
    mat = tp.MeshStandardMaterial()
    mat.alpha_hash = True
    mat.force_single_pass = True
    assert (light.shadow.intensity, light.shadow.radius, scene.background_blurriness,
            scene.background_intensity, scene.environment_intensity,
            round(scene.environment_rotation.y, 5), round(scene.background_rotation.x, 5),
            tex.channel, mat.alpha_hash, mat.force_single_pass) == \
        (0.25, 4.0, 0.5, 2.0, 0.5, 0.75, -0.5, 1, True, True)


def test_room_environment_lights_a_metal_sphere(renderer):
    env = tp.PMREMGenerator(renderer).from_scene(tp.RoomEnvironment(), 0.04)
    assert isinstance(env, tp.Texture)

    def centre_mean(environment):
        scene = tp.Scene()
        scene.background = tp.Background(0x000000)
        if environment is not None:
            scene.environment = environment
        mat = tp.MeshStandardMaterial()
        mat.metalness, mat.roughness = 1.0, 0.3
        scene.add(tp.Mesh(tp.SphereGeometry(1.0, 48, 32), mat))
        for _ in range(2):
            renderer.render(scene, _camera())
        return float(renderer.read_pixels()[55:95, 80:120].mean())

    assert centre_mean(env) > centre_mean(None) + 30


def test_composer_with_gtao_renders(renderer, lit_scene):
    floor = tp.Mesh(tp.PlaneGeometry(10, 10), tp.MeshStandardMaterial())
    floor.rotate_x(-1.5707963)
    floor.position.y = -1
    box = tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial())
    box.position.y = -0.5  # stands on the floor
    lit_scene.add(floor, box)
    cam = _camera()

    def render(with_gtao):
        composer = tp.EffectComposer(renderer)
        composer.add_pass(tp.RenderPass(lit_scene, cam))
        if with_gtao:
            gtao = tp.GTAOPass(lit_scene, cam, 200, 150)
            gtao.output = tp.GTAOPass.Output.Default
            gtao.update_gtao_material(radius=0.5, samples=8)
            composer.add_pass(gtao)
        composer.render()
        return renderer.read_pixels().astype(int)

    plain, occluded = render(False), render(True)
    assert plain.shape == (150, 200, 3)
    darkened = (plain - occluded).mean(axis=2)
    assert darkened[126:134, 80:120].mean() > 10, "no occlusion where the box meets the floor"
    assert darkened[75:105, 80:120].max() < 3, "occlusion on the open face of the box"


def test_god_rays_glow_where_the_air_is_lit(renderer):
    """The sun from the left, off screen; a wall keeps it from the lower half of the view."""
    scene = tp.Scene()
    scene.background = tp.Color(0, 0, 0)
    black = tp.MeshBasicMaterial()
    black.color = tp.Color(0, 0, 0)
    wall = tp.Mesh(tp.BoxGeometry(0.5, 20, 40), black)
    wall.position.set(-15, -10, -10)
    wall.cast_shadow = True
    sun, aim = tp.DirectionalLight(0xffffff, 3.0), tp.Object3D()
    sun.position.set(-30, 0, -10)
    aim.position.set(0, 0, -10)
    sun.set_target(aim)
    sun.cast_shadow = True
    sun.set_shadow_frustum(-25.0, 25.0, 25.0, -25.0)
    scene.add(wall, sun, aim)
    cam = tp.PerspectiveCamera(50, 200 / 150, 0.1, 100)
    was, renderer.shadow_map_enabled = renderer.shadow_map_enabled, True
    try:
        composer = tp.EffectComposer(renderer)
        composer.add_pass(tp.RenderPass(scene, cam))
        rays = tp.GodRaysPass(scene, cam, sun, density=0.05, max_distance=30.0, anisotropy=0.0)
        composer.add_pass(rays)
        composer.render()
        hazy = renderer.read_pixels().astype(float)
        rays.density = 0.0
        composer.render()
        clear = renderer.read_pixels()
    finally:
        renderer.shadow_map_enabled = was
    assert hazy[:60].mean() > 2.0 * hazy[90:].mean() + 10.0
    assert clear.max() == 0
