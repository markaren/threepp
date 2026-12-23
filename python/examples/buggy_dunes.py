"""A buggy in the dunes, and the android who drives it.

    python buggy_dunes.py                 # --vulkan for the deferred renderer, --physx for a PhysxWorld with
                                          # barrels to run into
    python buggy_dunes.py --shot out.png

He walks with W A S D, turned by the mouse with a button held, and runs with SHIFT. Beside the buggy E lets him
get in; then W is the throttle, S the brakes and the reverse gear, A and D steer and SPACE is the handbrake. E
again and he gets out. R puts the car back on its wheels, L switches its lamps.

Nothing here is loaded from a file: the car and the android are computed, and so are the dunes, with numpy.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threepp as tp

SUN = tp.Vector3(0.80, 0.42, 0.42)
STYLE = """
#bottom { position: absolute; left: 0; right: 0; bottom: 34px; display: flex; justify-content: center }
#hint { padding: 8px 16px; border-radius: 9px; font-size: 16px; color: white; background: rgba(14, 15, 17, 0.7) }
"""


# ---- the sand ---------------------------------------------------------------


def swell(x, z, longest, seed, waves=9):
    """Smooth unevenness between -1 and 1."""
    rng = np.random.default_rng(seed)
    total = np.zeros_like(x)
    for _ in range(waves):
        way, phase = rng.uniform(0, 2 * math.pi, 2)
        k = 2 * math.pi / (longest * rng.uniform(0.45, 1.0))
        total += np.sin(k * (x * math.cos(way) + z * math.sin(way)) + phase)
    return total / waves * 1.7


def height(x, z):
    """The dunes: long on the side the wind comes from, and steep behind the crest. Level where it starts."""
    def dunes(length, tall, heading, seed):
        across = x * math.sin(heading) + z * math.cos(heading)
        t = across / length + 0.55 * swell(x, z, 5 * length, seed)
        t -= np.floor(t)
        crest = 0.74
        side = np.where(t < crest, t / crest, (1 - t) / (1 - crest))
        return tall * side * side * (3 - 2 * side) * np.clip(0.62 + 0.75 * swell(x, z, 4 * length, seed + 1), 0.05, 1.25)

    sand = dunes(46.0, 5.0, 0.35, 11) + dunes(13.0, 0.55, 0.8, 21) + 0.9 * swell(x, z, 120, 31)
    near = np.clip((np.hypot(x, z) - 7) / 24, 0, 1)
    return sand * near * near * (3 - 2 * near)


def ground(half, step, hole=0.0):
    """A square of the dunes, `half` metres to each side, without the middle `hole`."""
    n = round(2 * half / step) + 1
    side = np.linspace(-half, half, n)
    x, z = np.meshgrid(side, side)
    y = height(x, z)
    dz, dx = np.gradient(y, step)
    normals = np.stack([-dx, np.ones_like(dx), -dz], -1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    # finer and paler on the crests, darker where it has collected in the hollows
    bow = np.gradient(np.gradient(y, step, axis=0), step, axis=0) + np.gradient(np.gradient(y, step, axis=1), step, axis=1)
    tone = np.clip(0.93 - 0.22 * np.clip(bow, -0.5, 0.5) + 0.05 * swell(x, z, 60, 41), 0.72, 1.06)[..., None]
    colors = np.array([0.80, 0.56, 0.32]) * tone ** np.array([1.0, 1.25, 1.6])

    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    if hole:
        middle = side[:-1] + 0.5 * step
        inside = np.abs(middle) < hole
        a = a[~(inside[:, None] & inside).ravel()]
    faces = np.stack([a, a + n, a + 1, a + 1, a + n, a + n + 1], -1)

    geometry = tp.BufferGeometry()
    geometry.set_attribute("position", np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32))
    geometry.set_attribute("normal", normals.reshape(-1, 3).astype(np.float32))
    # the ripples lie across the wind, as the dunes do
    geometry.set_attribute("uv", np.stack([0.84 * x - 0.54 * z, 0.54 * x + 0.84 * z], -1).reshape(-1, 2).astype(np.float32) / 6.0)
    geometry.set_attribute("color", colors.reshape(-1, 3).astype(np.float32))
    geometry.set_index(faces.ravel().astype(np.uint32))
    return geometry


def ripples(n=1024, size=6.0):
    """Wind ripples about 11 cm apart, as a normal map that repeats every `size` metres."""
    rng = np.random.default_rng(5)
    u, v = np.meshgrid(np.arange(n) / n, np.arange(n) / n)
    h = np.zeros((n, n))
    for _ in range(28):  # not quite alike, so that they fork and end as real ones do
        across, along = rng.integers(-10, 11), rng.integers(46, 64)
        h += np.sin(2 * math.pi * (across * u + along * v + rng.uniform()))
    h = 0.0045 * np.tanh(h / h.std()) + rng.normal(0, 0.0004, (n, n))
    step = size / n
    dx, dy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * step), (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * step)
    normal = np.stack([-dx, -dy, np.ones_like(h)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    texture = tp.data_texture(np.round(normal * 127.5 + 127.5).astype(np.uint8), srgb=False)
    texture.wrap_s = texture.wrap_t = tp.TextureWrapping.Repeat
    texture.anisotropy = 2  # further off they are to fade, not to draw lines
    return texture


def make_sand():
    material = tp.MeshStandardMaterial()
    material.vertex_colors = True
    material.roughness = 0.95
    material.normal_map = ripples()
    near = tp.Mesh(ground(150.0, 0.5), material)
    far = tp.Mesh(ground(900.0, 5.0, hole=150.0), material)
    for mesh in (near, far):
        mesh.receive_shadow = True
    return near, far


# ---- what is on it ----------------------------------------------------------


class Barrels:
    """Empty drums, for the PhysxWorld."""

    def __init__(self, scene, world, count=14):
        body = tp.CylinderGeometry(0.29, 0.29, 0.88, 40)
        material = tp.MeshStandardMaterial(color=0x2F6F9F, roughness=0.42, metalness=0.35)
        rim = tp.TorusGeometry(0.292, 0.012, 10, 48)
        for i in range(count):
            row = i // 5
            x, z = 5.0 + 0.75 * (i % 5) + 0.3 * row, 17.0 + 0.8 * row
            barrel = tp.Mesh(body, material)
            barrel.position.set(x, float(height(np.array(x), np.array(z))) + 0.46, z)
            for y in (-0.43, -0.15, 0.15, 0.43):
                ring = tp.Mesh(rim, material)
                ring.rotate_x(math.pi / 2)
                ring.position.y = y
                ring.cast_shadow = True
                barrel.add(ring)
            barrel.cast_shadow = barrel.receive_shadow = True
            scene.add(barrel)
            world.add_dynamic_convex(barrel, density=75.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shot", metavar="PNG", help="drive for a few seconds, write one picture and exit")
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--physx", action="store_true")
    args = parser.parse_args()
    if args.physx and not tp.HAS_PHYSX:
        parser.error("this build has no PhysX")

    canvas = tp.Canvas("threepp - a buggy in the dunes", width=1600, height=900, antialiasing=4, headless=bool(args.shot))
    renderer = (tp.VulkanRenderer if args.vulkan else tp.GLRenderer)(canvas)
    renderer.tone_mapping = tp.ToneMapping.ACESFilmic
    renderer.tone_mapping_exposure = 0.55
    renderer.shadow_map_enabled = True

    scene = tp.Scene()
    sky = tp.Sky()
    sky.scale.set(5000, 5000, 5000)
    sky.turbidity, sky.rayleigh, sky.sun_position = 2.5, 2.0, SUN
    if not args.vulkan:  # the sky is only looked at there: this is the light from it
        dome = tp.Scene()
        dome.add(sky)
        scene.environment = tp.PMREMGenerator(renderer).from_scene(dome, 0.0)
    scene.add(sky)
    scene.set_fog_exp2(0xD9C9B0, 0.0011)
    sun = tp.DirectionalLight(0xFFE2BC, 5.0)
    sun.cast_shadow = True
    sun.set_shadow_frustum(-24, 24, 24, -24)
    sun.shadow.map_size.set(4096, 4096)
    sun.shadow.normal_bias = 0.02
    focus = tp.Object3D()
    sun.set_target(focus)
    scene.add(sun)
    scene.add(focus)

    near, far = make_sand()
    scene.add(near)
    scene.add(far)

    # ---- the car, and who drives it
    car = tp.Buggy(paint=0x1F7F86, accent=0xE0E2E4, springs=0xD8451E)
    scene.add(car)
    car.shade(near.material)
    world = None
    if args.physx:
        world = tp.PhysxWorld()
        world.add_static_trimesh(near)
        world.add_static_trimesh(far)
        drive = tp.BuggyPhysics(world, car)
        Barrels(scene, world)
    else:
        drive = tp.BuggyDrive(car)
        drive.add_collider(near, grip=0.8)
        drive.add_collider(far, grip=0.8)
    drive.place(tp.Vector3(0, 0, 0))
    dust = tp.BuggyDust(color=0xF6EDDD, amount=0.8)
    scene.add(dust)

    android = tp.HumanoidModel.create()
    scene.add(android)
    controller = tp.CharacterController()
    controller.add_collider(near)
    controller.add_collider(far)
    controller.add_vehicle(drive)
    controller.teleport(tp.Vector3(3.4, 0.0, 3.4), -2.35)
    animator = tp.HumanoidAnimator.create(android)
    animator.set_ground(controller)
    controller.place(android)
    animator.reset(controller.motion())

    def step(dt, **keys):
        controller.update(dt, **keys)
        if world:
            world.step(dt)
            drive.update()
        else:
            drive.update(dt)
        controller.place(android)
        animator.update(dt, controller.motion())
        dust.update(dt, drive.dynamics)

    # ---- the camera, behind whoever is moving
    camera = tp.PerspectiveCamera(55, canvas.aspect(), 0.1, 6000)
    eye = {"yaw": -2.35, "pitch": 0.2, "distance": 4.2, "at": None, "held": None, "alone": 9.0}

    def follow(dt):
        driving = controller.vehicle is not None
        eye["alone"] += dt
        if driving and eye["held"] is None and eye["alone"] > 1.5:
            turn = math.remainder(drive.heading - eye["yaw"], 2 * math.pi)
            eye["yaw"] += turn * (1 - math.exp(-2.6 * dt))
            eye["pitch"] += (0.2 - eye["pitch"]) * (1 - math.exp(-1.5 * dt))
        eye["distance"] += ((7.2 if driving else 4.2) - eye["distance"]) * (1 - math.exp(-2.0 * dt))
        subject = car.position if driving else controller.position
        at = tp.Vector3(subject.x, subject.y + 1.2, subject.z)
        if eye["at"] is not None:  # it lets the bumps pass
            at.y = eye["at"].y + (at.y - eye["at"].y) * (1 - math.exp(-7.0 * dt))
        eye["at"] = at
        flat = eye["distance"] * math.cos(eye["pitch"])
        x, z = at.x - flat * math.sin(eye["yaw"]), at.z - flat * math.cos(eye["yaw"])
        y = max(at.y + eye["distance"] * math.sin(eye["pitch"]), float(height(np.array(x), np.array(z))) + 0.4)
        camera.position.set(x, y, z)
        camera.look_at(at)
        sun.position.set(at.x + 90 * SUN.x, at.y + 90 * SUN.y, at.z + 90 * SUN.z)
        focus.position.copy(at)

    if args.shot:
        controller.take_wheel(drive)
        dt, picture = 1 / 60, []
        goals = [tp.Vector3(6.2, 0, 17), tp.Vector3(-6, 0, 44)]
        eye["yaw"], eye["pitch"], eye["alone"] = -1.95, 0.14, -99.0
        if args.vulkan:
            renderer.render_scale = 1.0

        def frame():
            goal = goals[0] if car.position.z < goals[0].z - 1 else goals[1]
            hurry = min(1.0, max(-1.0, 0.5 * (9.0 - drive.dynamics.speed)))
            step(dt, forward=hurry, strafe=drive.dynamics.steer_to(goal))
            follow(dt)

        for _ in range(180):
            frame()

        def drawn():
            frame()
            renderer.render(scene, camera)
            picture[:] = [renderer.read_pixels()]

        for _ in range(24):
            canvas.animate_once(drawn)
        from PIL import Image
        Image.fromarray(picture[0]).save(args.shot)
        print("wrote", args.shot)
        return

    ui = tp.ui.Document(canvas)
    ui.add_style_sheet(STYLE)
    ui.load('<div id="bottom"><div id="hint"></div></div>')
    hint = ui.find("hint")
    pressed = set()
    canvas.on_key_pressed(lambda key, mods: pressed.add(key))

    def down(button, x, y):
        eye["held"] = (x, y)

    def up(button, x, y):
        eye["held"], eye["alone"] = None, 0.0

    def moved(x, y):
        if eye["held"] is None:
            return
        eye["yaw"] -= 0.005 * (x - eye["held"][0])
        eye["pitch"] = min(1.2, max(-0.15, eye["pitch"] + 0.005 * (y - eye["held"][1])))
        eye["held"] = (x, y)

    canvas.on_mouse_down(down)
    canvas.on_mouse_up(up)
    canvas.on_mouse_move(moved)

    def resized(w, h):
        camera.aspect = w / max(h, 1)
        camera.update_projection_matrix()
        renderer.set_size(w, h)

    canvas.on_window_resize(resized)
    clock = tp.Clock()

    def frame():
        dt = min(clock.get_delta(), 0.05)
        held = canvas.is_key_down
        if "R" in pressed:
            drive.recover()
        if "L" in pressed:
            car.headlights = not car.headlights
        step(dt, forward=held("W") - held("S"), strafe=held("A") - held("D"), run=held("SHIFT"), jump=held("SPACE"),
             view_yaw=eye["yaw"], use="E" in pressed)
        pressed.clear()
        follow(dt)
        hint.visible = controller.driving or controller.vehicle_in_reach is not None
        hint.text = f"{3.6 * abs(drive.dynamics.speed):.0f} km/h     E   get out" if controller.driving else "E   get in"
        renderer.render(scene, camera)
        ui.render(renderer)

    canvas.animate(frame)


if __name__ == "__main__":
    main()
